"""One local MolmoSpaces strict_v1 evaluation. Run in the simulator environment."""
import base64
import json
import os
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np

BENCH = ('molmospaces-bench-v1/holodeck-objaverse/FrankaPickHardBench/'
         'FrankaPickHardBench_20260206_json_benchmark')
PROMPT = 'pick up the cream candle.'


def bridge():
    """Only observations and actions cross the process boundary."""
    from flux3_serving import keys
    from positronic_model_server.serialization import serialise, deserialise
    from websockets.sync.client import connect

    with connect('ws://127.0.0.1:8000/api/v1/session',
                 additional_headers={'Authorization': 'Bearer local-preflight'},
                 max_size=32*1024*1024, open_timeout=30) as ws:
        while True:
            msg = deserialise(ws.recv(timeout=180))
            if msg.get('status') == 'ready':
                break
            if msg.get('status') not in ('waiting', 'loading'):
                raise RuntimeError(msg)
        sid = msg['session_id']
        for line in sys.stdin:
            packet = json.loads(line)
            obs = {keys.PROMPT: PROMPT, keys.JOINT_POSITION: np.asarray(packet['q']),
                   keys.GRIPPER_POSITION: np.array([packet['grip']], np.float32)}
            for name, encoded in zip((keys.EXTERIOR, keys.EXTERIOR_2, keys.WRIST),
                                     packet['views'], strict=True):
                buf = np.frombuffer(base64.b64decode(encoded), np.uint8)
                obs[name] = cv2.imdecode(buf, cv2.IMREAD_COLOR)[:, :, ::-1].copy()
            ws.send(serialise(dict(session_id=sid, observation=obs)))
            reply = deserialise(ws.recv(timeout=120))
            if 'error' in reply:
                raise RuntimeError(reply['error'])
            print(json.dumps(np.asarray(reply['result']['action']).tolist()), flush=True)
        ws.send(serialise(dict(session_id=sid, end_session=True)))
        if not deserialise(ws.recv(timeout=30)).get('end_session'):
            raise RuntimeError('Session did not close')


def encode(image):
    if isinstance(image, bytes):
        image = cv2.imdecode(np.frombuffer(image, np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1]
    ok, data = cv2.imencode('.jpg', cv2.resize(image, (640, 360))[:, :, ::-1],
                            [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise ValueError('Camera encoding failed')
    return base64.b64encode(data).decode('ascii')


def score():
    import env
    import mapping as m
    import protocol as p

    sim = env.MolmoSpacesEnv(Path(os.environ[m.ASSETS_DIR_ENV]), {}, env._HOOK)
    try:
        token = {**m.BenchmarkPath.parse(BENCH)._asdict(), m.TOKEN_EPISODE_INDEX: 295,
                 m.WITH_RIGHT_SHOULDER: True, m.WITH_OBJECT_IMAGE_POINTS: False,
                 m.TOKEN_SUCCESS_PROFILE: 'strict_v1', m.TOKEN_HORIZON_SEC: 20.0}
        frame = sim.reset(token)[p.SLOTS][0]
        obs = frame[p.FRAME_OBS]
        views = (next(k for k in m.LEFT_SHOULDER_CAMERAS if k in obs),
                 m.RIGHT_SHOULDER_CAMERA, next(k for k in sim._camera_names if 'wrist' in k))
        cmd = (['sudo', '-n'] if os.getenv('DOCKER_SUDO') == '1' else []) + ['docker', 'exec', '-i', '-e', 'PYTHONPATH=/opt/astra-lab/vendor:/opt/positronic-vendors',
               os.environ['POLICY_ID'], '/opt/flux-action/.venv/bin/python', '/tmp/score_candle.py', 'bridge']
        dt = 66000000
        last = np.r_[obs[p.OBS_JOINT_POS], 0.].astype(np.float32)
        pending = {}
        due = refusals = requests = 0
        with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as child:
            for tick in range(round(20e9 / dt) + 2):
                if tick == due:
                    packet = dict(q=np.asarray(obs[p.OBS_JOINT_POS]).tolist(),
                                  grip=float(obs[p.OBS_GRIP]), views=[encode(obs[k]) for k in views])
                    print(json.dumps(packet), file=child.stdin, flush=True)
                    actions = np.asarray(json.loads(child.stdout.readline()))
                    if (actions.ndim != 2 or actions.shape[1] != 8 or not 1 <= len(actions) <= 32
                            or not np.isfinite(actions).all()):
                        raise RuntimeError('Invalid policy response')
                    requests += 1
                    # Queue at 15 Hz, allowing two simulation ticks for the reply.
                    for i, action in enumerate(actions):
                        pending[tick + 2 + (i*10**9 + 15*dt - 1)//(15*dt)] = action
                    due = tick + 2 + (len(actions)*10**9 + 15*dt - 1)//(15*dt)
                last = pending.pop(tick, last)
                command = p.single_arm_action({p.COMMAND_TYPE: p.JOINT_POS,
                                               p.COMMAND_JOINT_POS: last[:7].astype(np.float32)},
                                              float(last[7]))
                frame = sim.step({0: command})[p.SLOTS][0]
                obs = frame[p.FRAME_OBS]
                refusals += int(obs.get(p.OBS_ARM_ERROR, False))
                if frame.get(p.FRAME_DONE):
                    break
            child.stdin.close()
            if child.wait(timeout=45):
                raise RuntimeError('Bridge failed')
        done = bool(frame.get(p.FRAME_DONE))
        success = done and bool(frame.get(p.FRAME_SUCCESS))
        print(json.dumps(dict(episode=295, profile='strict_v1', steps=tick+1, requests=requests,
                              done=done, success=success, refusals=refusals)))
        if not success or refusals:
            raise SystemExit(2)
    finally:
        sim.close()


if __name__ == '__main__':
    if sys.argv[1:] == ['bridge']:
        bridge()
    else:
        score()
