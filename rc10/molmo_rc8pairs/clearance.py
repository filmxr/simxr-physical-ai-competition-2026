"""Drawer checks shared only by the optional carry-and-close routes."""
import cv2
import numpy as np
from .motion import move
from .vision import norm, UP


def open_front(op, views):
    """Require one three-handle stack and an extended drawer in the other view."""
    from lab_drawer_geometry import drawer_front, handles
    front, side = [rgb for rgb, _ in views]
    if np.ptp(op.wrist_image) < 24 or not 0 <= op.measured_grip < .08:
        raise ValueError("unconfirmed open start")
    bars = [p for p, _, length in handles(front)
            if 215 < p[0] < 460 and 100 < p[1] < 260 and 17 < length < 70]
    if len(bars) != 3:
        raise ValueError("ambiguous cabinet")
    top, mid, bottom = sorted(bars, key=lambda p:p[1])
    if (abs(top[0]-bottom[0]) > 12 or not 32 < bottom[0]-mid[0] < 83
            or not 23 < mid[1]-top[1] < 64 or not 23 < bottom[1]-mid[1] < 64):
        raise ValueError("ambiguous middle drawer")
    dark = cv2.cvtColor(side, cv2.COLOR_RGB2GRAY) < 55
    # Near silhouette must protrude below a light gap and join the side panel.
    if (dark[121:143,264:282].mean() > .35 or dark[177:198,264:335].mean() < .90
            or dark[136:265,337:465].mean() < .87):
        raise ValueError("missing side of open cabinet")
    result = drawer_front([front, side], op.calibration, False, middle=True)
    if result is None:
        raise ValueError("missing middle handle")
    handle, out = result
    if not (.34 < handle[0] < .60 and .075 < handle[1] < .23 and out[1] > .94):
        raise ValueError("uncertain drawer direction")
    return handle, out


def release(op, destination, rotation, grip, band):
    """Place by gravity with the fingers clear of the rim and the upper handle."""
    def check_grasp():
        if not (band[0] < op.measured_grip < band[1] and
                abs(op.measured_grip-grip) < .045 and op.grip == 1.):
            raise ValueError("carry grip changed")
    check_grasp()
    yield from move(op, destination, rotation, stride=.012)
    check_grasp()
    if op.ik_fail_run or norm(op.site()[:3,3]-destination) >= .004:
        raise ValueError("release pose unconfirmed")
    for value in np.linspace(.90, 0., 10):
        op.grip = float(value)
        yield from op.step(destination, rotation)
    yield from op.wait(6, rotation)
    if not 0 <= op.measured_grip < .075:
        raise ValueError("release unconfirmed")
    yield from move(op, np.r_[destination[:2],1.116], rotation, stride=.014)
