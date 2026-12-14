"""Run inside the offline container. Static inputs test serving, not task success."""
import time
from pathlib import Path
from urllib.request import Request, urlopen

import cv2
import numpy as np
from websockets.sync.client import connect
from positronic_model_server.serialization import serialise, deserialise
from flux3_serving import keys

headers = {'Authorization': 'Bearer local-preflight'}
probe = Request('http://127.0.0.1:8000/api/v1/keepalive', method='POST', headers=headers)
for _ in range(240):
    try:
        urlopen(probe, timeout=2).close()
        break
    except OSError:
        time.sleep(2)
else:
    raise TimeoutError('Policy did not start')

root = Path('/opt/astra-lab/standard_molmo')
a, b = [cv2.resize(cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB), (640, 360))
        for path in sorted(root.glob('295-*.png'))]
for prompt, rows in [('pick up the cream candle.', 6), ('router fallback check', 32)]:
    sample = {keys.PROMPT: prompt, keys.EXTERIOR: a, keys.EXTERIOR_2: b,
              keys.WRIST: np.zeros((360, 640, 3), np.uint8),
              keys.GRIPPER_POSITION: np.zeros(1, np.float32),
              keys.JOINT_POSITION: np.array([0., -.31, 0., -1.65, 0., 1.522, 0.], np.float32)}
    with connect('ws://127.0.0.1:8000/api/v1/session', additional_headers=headers,
                 max_size=32*1024*1024, open_timeout=30) as ws:
        deadline = time.monotonic() + 180
        while True:
            hello = deserialise(ws.recv(timeout=max(1., deadline - time.monotonic())))
            if hello.get('status') == 'ready':
                break
            if hello.get('status') not in ('waiting', 'loading') or time.monotonic() > deadline:
                raise RuntimeError(hello)
        sid = hello['session_id']
        meta = hello['meta']
        if (meta['checkpoint_id'] != '/opt/phail-molmo20000' or
                len(set(meta['effective_params']['image_mappings'].values())) != 3):
            raise RuntimeError('Unexpected checkpoint or camera configuration')
        ws.send(serialise(dict(session_id=sid, observation=sample)))
        reply = deserialise(ws.recv(timeout=120))
        if 'error' in reply:
            raise RuntimeError(reply['error'])
        action = np.asarray(reply['result']['action'])
        if action.shape != (rows, 8) or not np.isfinite(action).all():
            raise RuntimeError((prompt, action.shape))
        ws.send(serialise(dict(session_id=sid, end_session=True)))
        if not deserialise(ws.recv(timeout=30)).get('end_session'):
            raise RuntimeError('Session did not close')
        print('PASS', prompt, action.shape)
