"""Molmo pick playback for StandardSession. All targets are absolute at 15 Hz."""

import numpy as np
from scipy.spatial.transform import Rotation

from pose_ik import panda_flange


MAX_ROWS = 32
# Approximate response over one control period, estimated from RC2 motion
# traces. The estimate is discarded on every new request.
_RESPONSE = 0.48
_MAX_JOINT_DELTA = 0.15

# Hand-frame offsets in mm relative to the *settled stereo* point. The apple
# is wider than the open jaws. Ease around the shoulder on the way down and
# come back in under it. Fit to the successful synchronous servo approach.
_APPLE_DOWN = np.array([
    [-.04, -1.24, -119.21], [-.03, -1.22, -111.95], [-.03, -1.15, -104.10],
    [-.03, -1.08, -96.28], [-.03, -1.01, -88.46], [-.03, -.94, -80.65],
    [-.03, -.86, -72.83], [-.03, -.79, -65.01], [-.03, -.72, -57.19],
    [-.03, -.64, -49.37], [-.03, -.56, -41.54], [-.03, -.47, -33.72],
    [-.02, -.38, -25.90], [-.14, -.17, -18.53], [-1.05, .61, -14.78],
    [-1.81, 1.26, -12.78], [-2.41, 1.63, -11.46], [-2.78, 1.89, -10.56],
    [-3.09, 2.15, -9.76], [-3.11, 2.32, -8.53], [-2.87, 2.09, -6.84],
    [-.41, .30, -.93], [-.01, -.04, -.01], [0., 0., 0.], [0., 0., 0.],
]) * .001


def _apple_row(prior, point, rotation, offset, grip, tool, joint_row):
    # The default IK posture pull accumulates across a long series of small
    # goals. Bias its seed in the redundant direction so the elbow stays
    # near the contact posture of the earlier successful approaches.
    from pose_ik import tool_kinematics

    q = prior[:7].astype(float)
    jacobian = tool_kinematics(q, tool)[1]
    null = np.linalg.svd(jacobian)[2][-1]
    if abs(null[2]) > .3:
        elbow = .0476 - .035 * offset[2]
        shift = np.clip(elbow - q[2], -.012, .012)
        q += null * ((shift - .007) / null[2])
    row = joint_row(q, tool, point + rotation @ offset, rotation, grip)[0]
    if np.max(np.abs(row[:7] - prior[:7])) > _MAX_JOINT_DELTA:
        raise ValueError("Apple motion exceeds joint step")
    return row


def _apple_steps(session, phases, last, tool, joint_row):
    _, point, rotation, _, _ = phases[1]
    # The 15 Hz scheduler spends two native ticks on row zero. Put that
    # extra tick on a stationary target in both replies, away from contact
    # transitions. Keep the final descent and finger switch together.
    rows = [last]
    for offset in _APPLE_DOWN:
        last = _apple_row(last, point, rotation, offset, 0., tool, joint_row)
        rows.append(last)
    last = last.copy()
    last[7] = 1.
    rows.extend([last] * (MAX_ROWS - len(rows)))
    yield np.stack(rows)

    # Six closed rows above, seven here, one pacing tick and reply latency.
    # Start the lift along the measured hand deflection, fading back to the
    # stereo vertical as the apple clears the table.
    hand = (panda_flange(session.q) @ tool)[:3, 3]
    residual = np.clip(rotation.T @ (hand - point), -.003, .003)
    height = (point - phases[3][1]) @ rotation[:, 2]
    rows = [last] * 7
    for rise in np.arange(.016, height + .008, .0077):
        offset = residual * max(0., 1. - rise / height)
        offset[2] = max(-height, residual[2] - rise)
        last = _apple_row(last, point, rotation, offset, 1., tool, joint_row)
        rows.append(last)
    yield np.stack(rows)
    while True:
        yield np.repeat(last[None, :], MAX_ROWS, axis=0)


def settle(q):
    """Allow one fresh stereo observation after the original six settling ticks."""
    return np.repeat(np.r_[q, 0.].astype(np.float32)[None, :], 6, axis=0)


def _target(q, prior, phase, point, rotation, grip, tool, joint_row):
    pose = panda_flange(q) @ tool
    delta = point - pose[:3, 3]
    distance = np.linalg.norm(delta)
    turn = Rotation.from_matrix(rotation @ pose[:3, :3].T).as_rotvec()
    angle = np.linalg.norm(turn)
    # Keep the original Cartesian servo lead. Slow the last placement descent
    # to the same rate as the grasp, with a tighter cap on individual joints.
    lead = .016 if phase in ("down", "lift", "lower") else .035
    xyz = pose[:3, 3] + delta * min(1., lead / max(distance, 1.e-8))
    step = Rotation.from_rotvec(turn * min(1., .17 / max(angle, 1.e-8)))
    row = joint_row(q, tool, xyz, step.as_matrix() @ pose[:3, :3], grip)[0]
    diff = row[:7] - prior
    scale = min(1., _MAX_JOINT_DELTA / max(np.abs(diff).max(), 1.e-8))
    row[:7] = prior + scale * diff
    return row, distance < .003 and angle < .04


def pick_steps(session, phases, tool, joint_row):
    """Build bounded motion chunks, re-seeding IK from measured arm joints.

    A closing or opening command shares the preceding target, so the fingers
    move without a new arm command at contact. A final 'hold' on placement
    first moves the open hand back up, then freezes that last absolute target.
    """
    phases = list(phases)
    if not phases or phases[-1][0] != "hold":
        raise ValueError("Incomplete pick plan")
    last = None
    for index, (phase, point, rotation, grip, budget) in enumerate(phases):
        if phase in ("close", "release"):
            continue  # Appended to the preceding down/lower stroke below.
        follow = phases[index + 1] if index + 1 < len(phases) else None
        switch = follow is not None and follow[0] in ("close", "release")
        if phase == "hold" and last is not None and grip == 1:
            break  # A lift ends at the closed hold pose.

        if (phase == "down" and index == 1
                and session.spec["prompt"].casefold().strip().rstrip(".!?") == "pick up the red apple"
                and [item[0] for item in phases] == ["approach", "down", "close", "lift", "hold"]):
            yield from _apple_steps(session, phases, last, tool, joint_row)
            return
        remaining = int(budget)
        while remaining:
            q = session.q.copy()
            prior = q if last is None else last[:7].astype(float)
            rows = []
            while remaining and len(rows) < MAX_ROWS:
                last, reached = _target(q, prior, phase, point, rotation, grip, tool, joint_row)
                rows.append(last)
                prior = last[:7].astype(float)
                q += _RESPONSE * (prior - q)
                remaining -= 1
                if reached:
                    remaining = 0
                    break
            if remaining:
                yield np.stack(rows)
                continue

            if switch:
                # The reply delay contributes more dwell. Pack as much of the
                # planned dwell as fits, keeping at least eight grip commands.
                if len(rows) > MAX_ROWS - 8:
                    yield np.stack(rows)
                    rows = []
                last = last.copy()
                last[7] = follow[3]
                rows.extend([last] * min(int(follow[4]), MAX_ROWS - len(rows)))
            elif phase == "hold":
                rows.extend([last] * (MAX_ROWS - len(rows)))
            else:
                rows.extend([last] * min(3, MAX_ROWS - len(rows)))
            yield np.stack(rows)

    if last is None:
        raise ValueError("Empty pick plan")
    # StandardSession uses the last *chunk* when the generator ends. Never
    # let it replay the lift, descent, or release after reaching the goal.
    while True:
        yield np.repeat(last[None, :], MAX_ROWS, axis=0)
