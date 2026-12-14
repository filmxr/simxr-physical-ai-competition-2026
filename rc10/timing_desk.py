"""Batch the RoboLab cube and desk waypoints for StandardSession at 15 Hz."""

from itertools import groupby

import numpy as np


MAX_ROWS = 18
# First-order estimate for one RoboLab tick, fitted to archived arm traces.
_RESPONSE = 0.29


def _stroke(step):
    # Keep the end of the approach and the entire finger dwell in one reply.
    phase = step[0]
    return {"close": "descend", "release": "lower"}.get(phase, phase)


def _chunks(steps):
    for _, group in groupby(steps, _stroke):
        stroke = list(group)
        size = len(stroke)
        count = (size + MAX_ROWS - 1) // MAX_ROWS
        # Reserve a full final reply around grasp/release. Balance the rest
        # so a long move never leaves a one-tick request at its end.
        if count > 1 and stroke[-1][0] in ("close", "release"):
            size -= MAX_ROWS
            count -= 1
        for i in range(count):
            yield stroke[i * size // count : (i + 1) * size // count]
        if size < len(stroke):
            yield stroke[size:]


def cube_steps(session, steps, tool, rotation, joint_row):
    """Yield absolute (N, 8) replies. The caller refreshes session.q before next()."""
    last = None
    for chunk in _chunks(steps):
        q = np.array(session.q, dtype=float, copy=True)
        rows = []
        for step in chunk:
            if len(step) == 3:
                _, xyz, grip = step
                turn = rotation
            else:
                _, xyz, turn, grip = step
            row = joint_row(q, tool, xyz, turn, grip)[0]
            rows.append(row)
            q += _RESPONSE * (row[:7] - q)
        actions = np.stack(rows).astype(np.float32, copy=False)
        last = actions[-1:].copy()
        yield actions

    if last is None:
        raise ValueError("Empty cube or desk plan")
    # StandardSession would otherwise replay the last whole reply on exhaustion.
    while True:
        yield np.repeat(last, MAX_ROWS, axis=0)
