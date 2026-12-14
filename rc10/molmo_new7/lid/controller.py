"""Pinch the raised bridge across its narrow dimension and clear the handle."""
import cv2
import numpy as np
from ..common import TABLE, UP, move, norm, ray, stereo


def handle(views):
    centers, lengths = [], []
    for rgb, _ in views:
        r, g, b = cv2.split(rgb.astype(np.int16))
        brass = (r-b > 12) & (g-b > 8) & (r-g < 34) & (r > 42) & (g > 30)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(brass.astype('uint8'))
        fits = []
        for i in range(1, n):
            x, y, w, h, count = stats[i]
            if not (120 < x and x+w < 527 and y > 115 and 12 < count < 1500 and
                    3 <= w <= 95 and 3 <= h < 36):
                continue
            rows, cols = np.where(labels == i)
            u, v = int(cols.mean()), int(rows.mean())
            below = rgb[v+9:v+41, u-30:u+30]
            if below.size and np.mean(below.max(axis=2) < 70) > .32:
                fits.append(np.c_[cols, rows])
        if len(fits) != 1:
            raise ValueError('no unique bridge above dark pan')
        centers.append(fits[0].mean(0))
        lengths.append(fits[0])
    point = stereo(views, centers)
    if not (.085 < point[2]-TABLE < .146 and .29 < point[0] < .50 and -.42 < point[1] < -.23):
        raise ValueError('unsupported bridge position')
    # One camera looks nearly along the rail. Use the other to measure its yaw.
    pixels = lengths[1]
    if np.ptp(pixels[:, 0]) < 32 or np.ptp(lengths[0][:, 0]) > 25:
        raise ValueError('unexpected bridge aspect')
    _, s, axes = np.linalg.svd(pixels-centers[1], full_matrices=False)
    if s[0] < 2.2*s[1]:
        raise ValueError('uncertain bridge direction')
    def unproject(p):
        origin, direction = ray(views[1], p)
        return (origin + (point[2]-origin[2])/direction[2]*direction)[:2]
    axis = unproject(centers[1]+18*axes[0])-unproject(centers[1]-18*axes[0])
    axis /= norm(axis)
    if abs(axis @ np.array([.68, -.73])) < .92:
        raise ValueError('unexpected rail angle')
    return point, axis


def _carry(op, pick, goal, rotation):
    """Estimate load deflection from tool feedback while holding the bridge."""
    pinch = op.measured_grip
    bias = np.zeros(3)
    # Allow for either calibrated table plane. Open just above the higher
    # support, keeping the original clearance relative to that plane.
    landing = np.r_[goal[:2], TABLE+.015+.066]
    for target, stride, tol in ((pick+.096*UP, .009, .003),
                                (goal+.096*UP, .013, .003),
                                (landing, .008, .004)):
        for _ in range(72):
            if op.ik_fail_run or not .32 < op.measured_grip < .986 or abs(op.measured_grip-pinch) > .09:
                raise ValueError('bridge pinch unconfirmed')
            pose = op.site()
            here = pose[:3, 3]
            delta = target-here
            gap = norm(delta)
            if gap < tol and norm(pose[:3, :3]-rotation) < .045:
                break
            step = delta*min(1., stride/max(gap, 1.e-7))
            yield from op.step(here+step+bias, rotation)
            # Unloaded approaches cover about 3/4 of a commanded step by
            # the next observation. Correct only the remaining shortfall.
            travel = op.site()[:3, 3]-here
            correction = np.clip(.45*(step-travel/.75), -.004, .004)
            bias = np.clip(bias+correction, [-.006,-.006,0.], [.006,.006,.017])
        else:
            raise ValueError(f'loaded pose residual {gap:.4f} m')


def take_off(op, views):
    if not 0 <= op.measured_grip < .05:
        raise ValueError('expected open fingers')
    bridge, axis = handle(views)
    rotation = op.down_rotation([-axis[1], axis[0]])
    # Closing increases pad depth by about 14 mm. Keep the pads below the bar
    # centre but clear of the glass disk. Carry toward the open near side.
    pick = bridge + .004*UP
    goal = pick + [-.084, .355, 0.]
    print('Bridge', bridge.round(5), axis.round(4), flush=True)
    yield from move(op, pick+.116*UP, rotation, stride=.027, tol=.006)
    yield from move(op, pick, rotation, stride=.011, tol=.002)
    for i in range(1, 10):
        op.grip = i/9.
        yield from op.step(pick, rotation)
    yield from op.wait(4, rotation)
    yield from _carry(op, pick, goal, rotation)
    for grip in (.75, .5, .25, 0.):
        op.grip = grip
        yield from op.wait(2, rotation)
    yield from move(op, op.site()[:3, 3]+.10*UP, rotation)
