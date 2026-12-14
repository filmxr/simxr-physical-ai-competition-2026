"""15 Hz absolute joint replies for the drawer planner in StandardSession."""

import numpy as np
from scipy.spatial.transform import Rotation

from pose_ik import panda_flange


MAX_ROWS = 25
# Same within-reply estimate and successive command limit as timing_pick.
_RESPONSE = .48
_MAX_JOINT_DELTA = .15


def _error(q, goal, tool):
    _, point, rotation, _, _ = goal
    pose = panda_flange(q) @ tool
    delta = point - pose[:3, 3]
    turn = Rotation.from_matrix(rotation @ pose[:3, :3].T).as_rotvec()
    return pose, delta, turn


def _near(delta, turn):
    return np.linalg.norm(delta) < .003 and np.linalg.norm(turn) < .04


def _same_pose(a, b):
    return np.array_equal(a[1], b[1]) and np.array_equal(a[2], b[2])


def _target(q, last, goal, tool, joint_row):
    phase, _, _, grip, _ = goal
    pose, delta, turn = _error(q, goal, tool)
    lead = .016 if phase == "down" else .035
    xyz = pose[:3, 3] + delta * min(1., lead / max(np.linalg.norm(delta), 1.e-8))
    step = Rotation.from_rotvec(turn * min(1., .17 / max(np.linalg.norm(turn), 1.e-8)))
    row = joint_row(q, tool, xyz, step.as_matrix() @ pose[:3, :3], grip)[0]
    # Keep the cap across replies even when contact offsets the measured hand.
    prior = q if last is None else last[:7].astype(float)
    diff = row[:7] - prior
    row[:7] = prior + diff * min(1., _MAX_JOINT_DELTA / max(np.abs(diff).max(), 1.e-8))
    return row, _near(delta, turn)


def pick_steps(session, phases, tool, joint_row):
    """Consume one drawer plan, refreshing the arm estimate on each reply."""
    plan = list(phases)
    names = [p[0] for p in plan]
    pulling = names[1:3] == ["down", "close"]
    start = 3 if pulling else 1
    sweep = plan[start:-1]
    stroke = "pull" if pulling else "press"
    if (not sweep or names[0] != "approach" or names[-1] != "hold"
            or any(p[0] != stroke or p[4] != 1 for p in sweep)
            or any(p[4] <= 0 for p in plan)
            or (pulling and not _same_pose(plan[1], plan[2]))
            or not _same_pose(sweep[-1], plan[-1]) or sweep[-1][3] != plan[-1][3]):
        raise ValueError("Invalid drawer stroke or terminal hold")

    last = None
    for goal in plan[:start]:
        phase, _, _, grip, budget = goal
        if phase == "close":
            # Switch fingers on the last descent command. Keep every grip tick.
            last = last.copy()
            last[7] = grip
            for i in range(0, budget, MAX_ROWS):
                yield np.repeat(last[None, :], min(MAX_ROWS, budget - i), axis=0)
            continue

        remaining = budget
        while remaining:
            q = np.array(session.q, dtype=float, copy=True)
            first = remaining == budget
            # A handle can arrest the descent before the estimated endpoint.
            # Check the measured pose once, then use the remaining down budget
            # under contact without repeatedly stopping for predicted arrivals.
            if not first and _near(*_error(q, goal, tool)[1:]):
                break
            rows = []
            while remaining and len(rows) < MAX_ROWS:
                last, near = _target(q, last, goal, tool, joint_row)
                rows.append(last)
                q += _RESPONSE * (last[:7] - q)
                remaining -= 1
                if near and (first or phase == "approach"):
                    break
            yield np.stack(rows)
            if near and phase == "approach":
                break

    # Balance the one-tick waypoints across the fewest replies. Never pad a
    # stroke, interpolate between its samples, or stop on a proximity test.
    size = len(sweep)
    count = (size + MAX_ROWS - 1) // MAX_ROWS
    for i in range(count):
        q = np.array(session.q, dtype=float, copy=True)
        rows = []
        for goal in sweep[i * size // count : (i + 1) * size // count]:
            last, _ = _target(q, last, goal, tool, joint_row)
            rows.append(last)
            q += _RESPONSE * (last[:7] - q)
        yield np.stack(rows)

    # The hold shares the last stroke pose and grip. Exhaustion would cause
    # StandardSession to replay a moving reply, so stay here through timeout.
    while True:
        yield np.repeat(last[None, :], MAX_ROWS, axis=0)
