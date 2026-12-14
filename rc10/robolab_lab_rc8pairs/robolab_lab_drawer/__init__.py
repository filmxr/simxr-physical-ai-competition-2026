"""Book session used by the private laboratory adapter."""
from types import SimpleNamespace
import cv2
import numpy as np
from .controller import decode, plan, DOWN


def thumbnail(pair):
    return np.stack([cv2.resize(decode(im),(64,36),interpolation=cv2.INTER_AREA)
                     for im in pair]).astype(np.int16)


class Session:
    def __init__(self, prompt, pair, timing, tool, joint_row, *, bench=False):
        self.info, self.path = plan(prompt, pair, bench=bench)
        self.anchor = thumbnail(pair)
        self.prompt = prompt
        self.ctx = SimpleNamespace()
        self.program = timing.cube_steps(self.ctx, self.path, tool, DOWN, joint_row)
        self.sent = 0

    def advance(self, prompt, pair, joints):
        q = np.asarray(joints,dtype=float).reshape(7)
        small = thumbnail(pair)
        if small.shape!=self.anchor.shape:
            raise ValueError('Missing views')
        diff = np.minimum(abs(small[:,None]-self.anchor),40).mean(axis=(2,3,4))
        if (not np.isfinite(q).all() or self.prompt!=prompt or
                np.max(diff.diagonal())>17 or np.min(np.fliplr(diff).diagonal()-diff.diagonal())<6):
            raise ValueError('Camera, task or joint mismatch')
        self.ctx.q = q
        batch = next(self.program)
        if not np.isfinite(batch).all() or batch.shape[1]!=8:
            raise ValueError('Invalid reply')
        self.sent += len(batch)
        return batch
