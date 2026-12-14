"""Exercise the merged RC10 router on static references, without model inference."""
import shutil
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    sys.path.insert(0, str(ROOT / 'build/third_party/positronic-vendors'))
    from flux3_serving import keys

    sentinel = object()

    def fallback(session, observation):
        return {keys.ACTION: sentinel}

    sys.modules['flux3_serving.server'] = SimpleNamespace(
        Flux3Session=SimpleNamespace(infer=fallback))
    with tempfile.TemporaryDirectory() as tmp:
        for layer in ('runtime', 'rc10'):
            shutil.copytree(ROOT / layer, tmp, dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns('._*', '__pycache__'))
        sys.path.insert(0, tmp)
        import standard_router as router

        views = [cv2.resize(cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB), (640, 360))
                 for path in sorted((Path(tmp) / 'standard_molmo').glob('295-*.png'))]
        a, b = views

        def infer(prompt, first, second):
            obs = {keys.PROMPT: prompt, keys.EXTERIOR: first, keys.EXTERIOR_2: second,
                   keys.WRIST: np.zeros((360, 640, 3), np.uint8),
                   keys.GRIPPER_POSITION: np.zeros(1, np.float32),
                   keys.JOINT_POSITION: np.array([0., -.31, 0., -1.65, 0., 1.522, 0.], np.float32)}
            return router.infer(SimpleNamespace(_queries=0), obs)[keys.ACTION]

        for first, second in [(a, b), (b, a)]:
            action = infer('pick up the cream candle.', first, second)
            if action is sentinel or action.shape != (6, 8) or not np.isfinite(action).all():
                raise RuntimeError('Expected six finite controller commands')
        if infer('router fallback check', a, b) is not sentinel:
            raise RuntimeError('Unknown instruction did not reach the FLUX stub')
        print('PASS: pick in both camera orders and fallback dispatch (FLUX stubbed)')


if __name__ == '__main__':
    main()
