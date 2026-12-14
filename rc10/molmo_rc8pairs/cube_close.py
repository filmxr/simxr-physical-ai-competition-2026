"""Grasp the red-topped cube and release over the exposed middle drawer."""
import numpy as np
from .clearance import open_front, release
from .motion import close, held, move, pinch
from .vision import TABLE, UP, cube


def place(op, views):
    handle, out = open_front(op, views)
    source, closing = cube(views, drawer=True)
    if (source-handle) @ out < .115:
        raise ValueError("source behind drawer front")
    rotation = op.down_rotation(closing)
    pick = np.r_[source[:2], TABLE+.034]
    yield from move(op, pick+.12*UP, rotation)
    yield from pinch(op, pick, rotation)
    yield from move(op, np.r_[source[:2], 1.103], rotation, stride=.017)
    held(op)
    grip = op.measured_grip
    center = handle-.134*out
    yield from move(op, np.r_[center[:2], 1.103], rotation, stride=.018)
    # Front lip is about 57 mm above the handle. Allow a further 30 mm
    # for the grasp offset and pad sweep instead of descending to the floor.
    yield from release(op, center+.087*UP, rotation, grip, (.23, .49))
    approach = handle+.070*out
    rotation = op.down_rotation([out[1], -out[0], 0.])
    op.grip = 1.
    yield from move(op, approach+.161*UP, rotation)
    yield from close(op, approach, out, rotation, move)
    return {"phase": "completed drawer push"}
