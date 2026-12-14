"""Cross the open drawer before descending to the fork's pre-grasp."""
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from pose_ik import panda_flange
from .vision import TABLE, components, norm, project, triangulate, unique


def check_fork(views, source):
    """Reject mixed shoulders even when the red handle alone triangulates."""
    from expand_gate import utensil_profile

    tails, tips = [], []
    for view in views:
        image, _ = view
        neck, _ = utensil_profile(image)
        if neck >= .60:
            raise ValueError("fork neck too wide")
        grip = project(view, source)
        dark = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) < 190
        points = unique([p for p in components(dark, 51, 1799)
                         if norm(p - grip, axis=1).min() < 4], "fork outline")
        axis = np.linalg.svd(points - points.mean(0), full_matrices=False)[2][0]
        along = (points - grip) @ axis
        if along.mean() < 0:
            along = -along
        t = (along - along.min()) / np.ptp(along)
        tails.append(points[t <= .12].mean(0))
        tips.append(points[t >= .88].mean(0))
    # Allow common calibration error. A tip with worse stereo agreement
    # than the tail, beyond pixel rounding, is weak evidence for one fork.
    tail = triangulate(views, tails, .012)
    tip = triangulate(views, tips, .012)
    for view, a, b in zip(views, tails, tips, strict=True):
        if norm(project(view, tip) - b) > max(1., norm(project(view, tail) - a)):
            raise ValueError("fork tip mismatch")


def approach(op, center, rotation, handle, out):
    start = op.site()[:3, 3]
    target = np.r_[center, TABLE + .134]
    # Cross 60 mm beyond the measured front at a height clear of the upper
    # cabinet. Interpolate on the way to the handle of the fork, not sideways.
    travel = (target - start) @ out
    crossing = (handle - start) @ out + .060
    if not 0 < crossing < travel or start[2] < 1.200 or op.measured_grip > .045:
        raise ValueError("fork approach start")
    high = start + (target - start) * (crossing / travel)
    high[2] = 1.200
    goal = high
    for _ in range(64):
        pose = op.site()
        xyz, current = pose[:3, 3], pose[:3, :3]
        if norm(goal - xyz) < .004 and norm(current - rotation) < .055:
            if goal is target:
                return
            goal = target
        delta = goal - xyz
        position = xyz + delta * min(1., .022 / max(norm(delta), 1e-8))
        # A full wrist turn can exhaust the joint step budget even when
        # translation is small. Recompute the shortest arc from feedback.
        turn = Rotation.from_matrix(rotation @ current.T).as_rotvec()
        step = turn * min(1., .070 / max(norm(turn), 1e-8))
        attitude = Rotation.from_rotvec(step).as_matrix() @ current
        for action in op.step(position, attitude):
            joints = action[0, :7].astype(float)
            commanded = op.base @ panda_flange(joints) @ op.tool
            if (op.ik_fail_run or not np.isfinite(action).all()
                    or np.max(abs(joints - op.q)) > .14
                    or norm(commanded[:3, 3] - position) > .002
                    or norm(commanded[:3, :3] - attitude) > .010):
                raise ValueError("fork approach IK mismatch")
            yield action
    raise ValueError("fork approach residual")
