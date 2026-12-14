"""Private session adapter. No installation, model loading or global registration."""
import cv2
import numpy as np
from rc8_drawers_pack import STUDIO_HOME
from toolbin_gate import packet, working_rgb
from .controller import PROMPT, plan


def overview(pair):
    # Same capped full-frame comparison as StandardSession.check_views.
    # The moving arm crosses both outer edges during the reach.
    return np.stack([cv2.resize(rgb, (64, 36), interpolation=cv2.INTER_AREA)
                     for rgb in pair]).astype(np.int16)


class Reserve:
    """Create once per fresh episode. None permanently defers this episode to the parent."""
    def __init__(self, *, enabled=False):
        self.deferred = enabled is not True
        self.entry = None
        self.program = None

    def advance(self, router, observation):
        if self.deferred:
            return None
        try:
            k = router.keys
            prompt = observation.get(k.PROMPT)
            if not isinstance(prompt, str) or prompt != PROMPT:
                raise ValueError("Different instruction")
            pair, self.q = packet(router, observation, self.program is None)
            now = overview(pair)
            if self.entry is not None:
                change = np.minimum(np.abs(self.anchor - now), 32).mean(axis=(1, 2, 3))
                if pair[0].shape != self.shape or change.max() >= 16:
                    raise ValueError("Camera or scene changed")
            if self.program is None:
                if np.max(abs(self.q - STUDIO_HOME)) > .05:
                    raise ValueError("Arm away from home")
                # Reproduce the Stockholm 2x interpolation exactly across OpenCV builds.
                info, steps = plan(prompt, map(working_rgb, pair))
                if self.entry is None:
                    self.entry, self.anchor, self.shape = info, now, pair[0].shape
                    return {k.ACTION: np.repeat(np.r_[self.q, 0.].astype(np.float32)[None], 4, axis=0)}
                if self.entry["swapped"] != info["swapped"]:
                    raise ValueError("Changed shoulder order")
                # A reset may initially render the pre-displacement table. Both
                # views must pass again. Use only the settled yellow and red
                # locations, and require the fixed green neighbor to stay put.
                old = self.entry["landmarks"]["green"]
                if np.linalg.norm(np.subtract(old, info["landmarks"]["green"])) > .009:
                    raise ValueError("Scene changed during setup")
                self.program = router.timing_desk.cube_steps(
                    self, steps, router.CUBE_TOOL, router.CUBE_ROTATION, router.joint_row)
            rows = next(self.program)
            if (rows.dtype != np.float32 or rows.ndim != 2 or rows.shape[1] != 8
                    or not 1 <= len(rows) <= router.timing_desk.MAX_ROWS or not np.isfinite(rows).all()
                    or np.any(rows[:, :7] < router.policy.LOWER - .005)
                    or np.any(rows[:, :7] > router.policy.UPPER + .005)
                    or not np.isin(rows[:, 7], (0., 1.)).all()):
                raise ValueError("Invalid arm reply")
            return {k.ACTION: rows}
        except (ValueError, KeyError, TypeError, ArithmeticError, IndexError, AttributeError,
                StopIteration, OSError, cv2.error, np.linalg.LinAlgError):
            self.deferred = True
            return None
