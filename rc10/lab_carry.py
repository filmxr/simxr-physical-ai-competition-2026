"""Small absolute joint trajectories between measured Molmo grasp checks."""
import numpy as np
from pose_ik import joint_targets, panda_flange


def ease(t):
    x = np.clip(t, 0., 1.)
    return x*x*(3. - 2.*x)


def travel(rows, ramp=5):
    """Trapezoid with unit integrated distance. Reserve the first double tick."""
    t = np.arange(rows, dtype=float)
    velocity = np.minimum(np.minimum(t, rows-t), ramp)
    return velocity.cumsum() / velocity.sum()


def trajectory(op, waypoints):
    """Start from the measured hand. Do not send a partial or unreachable path."""
    from policy import LOWER, UPPER
    q = op.q.copy()
    rows = []
    inv = np.linalg.inv(op.world_from_armbase())
    for xyz, rotation in waypoints:
        target = np.eye(4)
        target[:3, 3], target[:3, :3] = xyz, rotation
        goal = inv @ target
        command = joint_targets(goal, q, op.tool, LOWER, UPPER)
        if not np.isfinite(command).all() or np.max(abs(command - q)) > .155:
            return None
        solved = panda_flange(command) @ op.tool
        if (np.linalg.norm(solved[:3, 3] - goal[:3, 3]) > .006
                or np.linalg.norm(solved[:3, :3] - goal[:3, :3]) > .06):
            return None
        rows.append(np.r_[command, op.grip])
        q = command
    if not 1 <= len(rows) <= 32:
        return None
    return np.asarray(rows, dtype=np.float32)
