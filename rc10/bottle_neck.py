"""Carry a horizontal clear bottle by its neck, using the two shoulder images."""
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from lab_remaining_vision import (TABLE, UP, components, norm, ordered, project,
                                  triangulate, unique, box_rim)
from lab_remaining_motion import held, move, let_go


def outline(views, base, direction, radius=.046):
    """Score the projected bottom ring and both barrel tangents in each view."""
    n = len(base)
    ref = np.broadcast_to([0., 0., 1.], (n, 3)).copy()
    ref[abs(direction[:, 2]) > .95] = [1., 0., 0.]
    side = np.cross(direction, ref)
    side /= norm(side, axis=1)[:, None]
    top = np.cross(side, direction)
    a = np.arange(32)*np.pi/16
    circle = base[:, None] + radius*(np.cos(a)[:, None]*side[:, None] +
                                      np.sin(a)[:, None]*top[:, None])
    barrel = base[:, None] + np.linspace(.015, .175, 13)[:, None]*direction[:, None]
    costs = []
    for view in views:
        rgb, camera = view
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 8, 20)
        dt = cv2.distanceTransform((edges == 0).astype('uint8'), cv2.DIST_L2, 3)
        normal = np.cross(direction, base-np.asarray(camera['camera_to_world'])[:3, 3])
        normal *= radius / np.maximum(norm(normal, axis=1)[:, None], 1.e-6)
        pts = np.concatenate((circle, barrel+normal[:, None], barrel-normal[:, None]), axis=1)
        uv = project(view, pts).astype('f')
        d = cv2.remap(dt, uv, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=12)
        costs.append(np.minimum(d, 8).mean(1))
    return np.sum(costs, axis=0)


def locate(views):
    pixels = []
    for rgb, _ in views:
        h, s, val = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
        blue = (h > 90) & (h < 138) & (s > 34) & (val > 30)
        cap = unique([p for p in components(blue, 13, 300)
                      if 3 <= np.ptp(p[:, 0]) < 24 and 3 <= np.ptp(p[:, 1]) < 24], 'cap')
        pixels.append(cap.mean(0))
    cap = triangulate(views, pixels, .015)
    if not .032 < cap[2]-TABLE < .071:
        raise ValueError('neck elevation')
    angles, length = np.meshgrid(np.deg2rad(np.arange(-180, 180, 2)), np.arange(.270, .294, .004))
    axis = np.c_[np.cos(angles.ravel()), np.sin(angles.ravel()), np.zeros(angles.size)]
    base = cap-axis*length.reshape(-1, 1)
    valid = (base[:, 0] > .22) & (base[:, 0] < .77) & (abs(base[:, 1]) < .46)
    score = np.where(valid, outline(views, base, axis), 100.)
    i = np.argmin(score)
    if score[i] > 5.2 or np.min(score[axis@axis[i] < .96], initial=100.) < score[i]+.28:
        raise ValueError('ambiguous barrel')
    axis, base = axis[i], base[i]
    # Oblique views often expose only the outer half of the cap. Recover
    # its center from the bottom ring and both sides of the straight barrel.
    # Model lengths are measured in the shoulder calibration convention.
    side = np.cross(UP, axis)
    change, length, transverse = np.meshgrid(np.deg2rad(np.arange(-4, 5)),
                                             np.arange(-.018, .011, .002),
                                             np.arange(-.008, .009, .002))
    slope = change.reshape(-1, 1)
    directions = np.cos(slope)*axis + np.sin(slope)*side
    centers = cap + length.reshape(-1, 1)*axis + transverse.reshape(-1, 1)*side
    centers[:, 2] = TABLE+.051
    bases = centers-.2795*directions
    cost = outline(views, bases, directions)
    best = cost.argsort()[:9]
    if cost[best[0]] > 4.5 or np.ptp(length.ravel()[best]) > .012:
        raise ValueError('inconsistent neck registration')
    axis = directions[best].mean(0)
    axis /= norm(axis)
    cap = np.median(centers[best], axis=0)
    base = cap-.2795*axis
    rim, yaw = box_rim(views, (cap+base)/2)
    u = np.array([np.cos(yaw), np.sin(yaw)])
    frame = np.array([u, [-u[1], u[0]]]).T
    # The neck is narrow enough for a partially closed approach. Check both
    # ends of the bottle and the swept finger width in the fitted rim frame.
    pick = cap[:2]-.0215*axis[:2]
    offsets = (np.array([base[:2], cap[:2], pick])-rim)@frame
    free = [.147, .193]-abs(offsets)
    across = np.cross(UP, axis)
    required = .052*abs(across[:2]@frame)+.015*abs(axis[:2]@frame)
    if min(free[0]) < .021 or min(free[1]) < .024 or min(free[2]-required) < .003:
        raise ValueError('neck outside safe opening')
    return pick, rim, axis, cap


def pitch(views, pivot, axis):
    # The cap disappears between the pads. Use the far end of the body.
    a, dist, yaw = np.meshgrid(np.arange(-.50, 1.65, .025), [.245, .257, .269],
                                np.arange(-.12, .13, .04))
    a, yaw = a.ravel(), yaw.ravel()
    horizontal = np.cos(yaw[:, None])*axis+np.sin(yaw[:, None])*np.cross(UP, axis)
    direction = np.cos(a[:, None])*horizontal+np.sin(a[:, None])*UP
    base = pivot+.014*UP-dist.reshape(-1, 1)*direction
    score = outline(views, base, direction)
    k = np.argmin(score)
    if score[k] > 6.0 or np.min(score[abs(a-a[k]) > .30]) < score[k]+.3:
        raise ValueError('held barrel unresolved')
    print('Neck pitch', round(float(a[k]), 3), round(float(score[k]), 3), flush=True)
    return float(a[k])


def transfer(op, views):
    pick, rim, axis, cap = locate(views)
    across = np.cross(UP, axis)
    # Keep both the finger and its wider coupler inside the rim. Bias
    # the descent inward until the pads are below the top of the barrel.
    inward = np.sign((pick-rim)@across[:2])
    vertical = op.down_rotation(across)
    def wrist(lean, correction):
        return (Rotation.from_rotvec(correction*across).as_matrix()
                @ Rotation.from_rotvec(lean*inward*axis).as_matrix() @ vertical)
    rot = wrist(.405, 0.)
    point = np.r_[pick, TABLE+.037]
    approach = point-.004*inward*across
    print('Neck fit', point.round(4), cap.round(4), axis.round(3), rim.round(4), flush=True)
    yield from move(op, approach+.206*UP, rot)
    for opening in (.12, .24, .36):
        op.grip = opening
        yield from op.step(approach+.206*UP, rot)
    yield from move(op, approach+.063*UP, rot, stride=.012)
    yield from move(op, point, rot, stride=.008, tol=.0024)
    for grip in np.linspace(.40, 1., 8):
        op.grip = grip
        yield from op.step(point, rot)
    yield from op.wait(4, rot)
    if not .30 < op.measured_grip < .87:
        raise ValueError('neck grasp unconfirmed')

    # The barrel can pitch down as the neck rises. Keep its bottom in the
    # opening, then compensate progressively once the linkage is clear.
    yield from move(op, approach+.102*UP, rot, stride=.009)
    held(op)
    for t in np.linspace(.1, 1., 10):
        rot = wrist(.405-.27*t, .23*t)
        pose = approach + (.102+.143*t)*UP - t*(.017*axis+.010*inward*across)
        yield from move(op, pose, rot, stride=.009)
    held(op)
    # Rise before drawing the wrist inward. Rotating at full extension
    # would put the elbow at its reach limit on the far side of the bin.
    high = pose+.043*UP-.017*axis
    yield from move(op, high, rot, stride=.009)
    held(op)
    angle = pitch(ordered(op), op.site()[:3, 3], axis)
    correction = np.clip(angle, -.24, .36)
    lift = np.r_[min(high[0], .503), high[1]+.018, high[2]]
    for t in np.linspace(.1, 1., 10):
        rot = wrist(.135, .23+correction*t)
        yield from move(op, high+t*(lift-high), rot, stride=.009)
    held(op)
    angle = pitch(ordered(op), op.site()[:3, 3], axis)
    if abs(angle) > .30:
        raise ValueError('barrel not level after lift')
    end = np.r_[rim+[.015, .464], lift[2]]
    yield from move(op, end, rot, stride=.014)
    held(op)
    yield from move(op, np.r_[end[:2], TABLE+.052], rot, stride=.012)
    held(op)
    yield from let_go(op, rot)
    yield from move(op, end, rot)
    return {'phase': 'released'}
