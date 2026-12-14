"""Thin pen transfer using the calibrated marker grip and a tipped release."""
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from .vision import TABLE, UP, norm


def ray(view, pixel):
    rgb, camera = view
    m = np.asarray(camera['camera_to_world'])
    h, w = rgb.shape[:2]
    focal = h/(2*np.tan(np.deg2rad(camera['vertical_fov_deg'])/2))
    return m[:3, 3], m[:3, :3] @ np.r_[pixel - np.array([w-1, h-1])/2, focal]


def stereo(views, pixels, tolerance=.020):
    (a, u), (b, v) = [ray(view, p) for view, p in zip(views, pixels, strict=True)]
    s, t = np.linalg.lstsq(np.c_[u, -v], b-a, rcond=None)[0]
    p, q = a+s*u, b+t*v
    center = (p+q)/2
    if (min(s, t) <= 0 or norm(p-q) > tolerance or
            not (.22 < center[0] < .81 and abs(center[1]) < .51)):
        raise ValueError('inconsistent shoulder rays')
    return center


def shaft(rgb, receiver):
    # At video resolution the pen is only two pixels high in the far view.
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    mask = (gray < 70) & (np.ptp(rgb, axis=2) < 40)
    # Compression can turn a section of the far red rim into a thin black
    # arc. Exclude its whole neighbourhood before labelling barrel segments.
    x0, y0 = np.rint(receiver).astype(int)
    mask[max(y0-44,0):y0+45, max(x0-61,0):x0+62] = False
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype('uint8'))
    choices = []
    for i in range(1, n):
        x, y, w, h, count = stats[i]
        if not (120 < x and x+w < 515 and 155 < y and y+h < 349 and
                22 < count < 545 and 22 < max(w,h) < 100):
            continue
        rows, cols = np.where(labels == i)
        pts = np.c_[cols, rows]
        _, s, axes = np.linalg.svd(pts-pts.mean(0), full_matrices=False)
        if s[0] < 5*s[1] or s[1] > 2.4*np.sqrt(count):
            continue
        axis = axes[0] * np.sign(axes[0,0])
        lo, hi = np.percentile((pts-pts.mean(0))@axis, [2,98])
        choices.append(pts.mean(0)+np.outer([lo,hi], axis))
    if len(choices) != 1:
        raise ValueError('no unique thin shaft')
    return choices[0]


def bowl(rgb):
    r, g, b = cv2.split(rgb.astype(np.int16))
    mask = (r > 1.55*g) & (r > 1.35*b) & (r > 25)
    n, labels, stats, centers = cv2.connectedComponentsWithStats(mask.astype('uint8'))
    candidates = [i for i, (x,y,w,h,area) in enumerate(stats)
                  if 100 < x and x+w < 496 and 160 < y and 240 < area < 3600 and 1.2 < w/h < 3.]
    if len(candidates) != 1:
        raise ValueError('red bowl ambiguous')
    return centers[candidates[0]]


def geometry(views):
    receivers = [bowl(rgb) for rgb,_ in views]
    spans = [shaft(rgb, center) for (rgb,_),center in zip(views,receivers,strict=True)]
    center = stereo(views, [p.mean(0) for p in spans])
    ends = np.array([stereo(views, pair, .024) for pair in zip(*spans)])
    axis = ends[1,:2]-ends[0,:2]
    length = norm(axis)
    target = stereo(views, receivers, .029)
    if not (.097 < length < .168 and -.011 < center[2]-TABLE < .024
            and np.ptp(ends[:,2]) < .026 and .012 < target[2]-TABLE < .066
            and .34 < center[0] < .54 and -.36 < center[1] < -.19
            and .48 < target[0] < .68 and .23 < target[1] < .42):
        raise ValueError('pen or bowl outside transfer range')
    return center[:2], axis/length, target[:2]


def insert(op, views):
    from lab_marker_geometry import _support_height
    center, axis, goal = geometry(views)
    print('Pen', center.round(5), axis.round(5), goal.round(5), flush=True)
    hinge = np.r_[-axis[1], axis[0], 0.]
    rotation = op.down_rotation(hinge)
    if (yield from op.go(np.r_[center, TABLE+.17], rotation, tol=.005)) > .016:
        raise ValueError('pen hover')
    depth = op.site()[2,3]-op.finger_bottom()
    support = yield from _support_height(op, center, rotation, depth)
    if support is None:
        raise ValueError('unconfirmed pen support')
    pick = np.r_[center, support+depth+.0015]
    if (yield from op.go(pick, rotation, tol=.0025, limit=45)) > .008:
        raise ValueError('pen descent')
    for i in range(32):
        site = op.site()[:3,3]
        gap = op.finger_bottom()-support
        if not -.003 < gap < .011 or norm(site[:2]-center) > .005:
            raise ValueError('pen pad drift')
        op.grip = min(1., (i+1)/15)
        corrected = np.r_[center, site[2]+np.clip(.0013-gap, -.0017, .0017)]
        yield from op.step(corrected, rotation)
    yield from op.wait(6, rotation)
    origin = op.site()[:3,3]
    local = op.site()[:3,:3].T @ (np.r_[center,support+.004]-origin)
    if (yield from op.go(origin+.13*UP, rotation)) > .016 or not .72 < op.measured_grip < .995:
        raise ValueError(f'pen grip unconfirmed {op.measured_grip:.4f}')
    if (yield from op.go(np.r_[goal,origin[2]+.13],rotation,tol=.006)) > .015:
        raise ValueError('pen carry unreachable')
    # Lower the near end first so the shaft cannot bridge the narrow rim.
    if axis @ (goal-op.world_from_armbase()[:2,3]) > 0:
        hinge = -hinge
    pivot = op.site()[:3,3]
    for angle in np.linspace(0, np.deg2rad(40), 11)[1:]:
        tip = Rotation.from_rotvec(hinge*angle).as_matrix() @ rotation
        yield from op.step(pivot, tip)
        yield from op.wait(3, tip)
    target = seat(goal, support, tip, local, hinge)
    if (yield from op.go(target,tip,tol=.004)) > .010 or op.measured_grip >= .995:
        raise ValueError('pen insertion unreachable or grip lost')
    yield from op.wait(5,tip)
    op.grip = 0.
    yield from op.wait(18,tip)
    yield from op.go(op.site()[:3,3]+.09*UP,tip)
    yield from op.wait(20,tip)


def seat(goal, support, tip, local, hinge):
    up = np.array([0., 0., 1.])
    # Move the low end towards the centre of the base. Offset the grip
    # along the shaft towards its high end, then reduce the free fall.
    high_end = np.cross(up, hinge)
    return np.r_[goal, support + .055] + .010 * high_end - tip @ local
