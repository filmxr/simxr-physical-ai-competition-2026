"""Camera-only tabletop plans. Input RGB, output absolute DROID eef_frame at 15 Hz."""
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp

HERE = Path(__file__).parent
HAMMERS = 'Take out all the hammers and put them on the table'
ROUTES = frozenset((HAMMERS,))

# Calibration, arm convention and normalized matching adapted from robolab_sort.
AXES = Rotation.from_quat([[-.195, .399, .805, -.393], [.399, -.195, -.393, .805]])
ORIGINS = np.array([[.05, .57, .66], [.05, -.57, .66]])
ROTATION = np.array([[0., -1., 0.], [-1., 0., 0.], [0., 0., -1.]])
HOME = np.array([.3597, 0., .47177])

# Each feature has an expected height and left and right annotations
# (u, v, dx, dy, width, height). Offsets select less occluded texture.
FEATURES = {
    'red': (.122, (638,428,-8,-10,86,73), (442,317,21,12,103,58)),
    'handle': (.098, (703,418,-16,2,78,64), (467,356,28,-9,96,63)),
}


def shoulders(images):
    """Sort by the bright arm base in opposite lower corners at home."""
    try:
        pair = tuple(np.asarray(im) for im in images)
    except TypeError as exc:
        raise ValueError('Expected two shoulder images') from exc
    if len(pair) != 2 or any(im.dtype != np.uint8 for im in pair):
        raise ValueError('Expected two RGB uint8 shoulder views')
    if all(im.shape == (360, 640, 3) for im in pair):
        pair = tuple(cv2.resize(im, (1280, 720)) for im in pair)
    if any(im.shape != (720, 1280, 3) for im in pair):
        raise ValueError('Expected matching 640x360 or 1280x720 shoulders')
    a, b = [v[600:700, 1100:1200].mean() - v[600:700, 150:300].mean() for v in pair]
    if a > 20 and b < -20:
        return pair, False
    if b > 20 and a < -20:
        return pair[::-1], True
    raise ValueError('Ambiguous shoulder pair')


def project(point):
    rays = AXES.inv().apply(point - ORIGINS)
    return rays[:, :2] * [-500, 500] / rays[:, 2:] + [639.5, 359.5]


@lru_cache(maxsize=2 * (len(FEATURES)+3))
def reference(name, index):
    image = cv2.imread(str(HERE / f'{name}{index}.png'))
    if image is None:
        raise ValueError(f'Missing visual reference for {name}')
    return image


def backdrop(bgr):
    # Coarse appearance of the fixed room above the table and home arm.
    return cv2.resize(bgr[20:182,130:1150], (64,12), interpolation=cv2.INTER_AREA)


def mount(bgr, i):
    # Fixed crop of the wrist flange in each shoulder at the open home pose.
    x,y = ((851,198),(420,201))[i]
    return bgr[y-45:y+45,x-36:x+36]


def home_view(frame, i):
    table = frame[290:550,375:890]
    return (cv2.absdiff(backdrop(frame),reference('room',i)).mean() <= 4.5
            and table[:,:,2].mean() - table[:,:,0].mean() > 15
            and cv2.matchTemplate(mount(frame,i),reference('mount',i),
                                  cv2.TM_CCOEFF_NORMED)[0,0] > .89)


TOOLS = {'red': 18, 'handle': 19}


def peak(pair, name, i):
    u,v,dx,dy,w,h = FEATURES[name][i+1]
    ref = reference(name,i)
    search = 42
    x,y = u+dx-w//2-search, v+dy-h//2-search
    region = pair[i][y:y+h+2*search, x:x+w+2*search]
    corr = cv2.matchTemplate(region, ref, cv2.TM_CCOEFF_NORMED)
    _, score, _, (a,b) = cv2.minMaxLoc(corr)
    radius = TOOLS[name]
    cv2.circle(corr, (a,b), radius, -1, -1)
    patch = region[b:b+h,a:a+w]
    bias = np.abs(patch.mean((0,1)) - ref.mean((0,1)))
    detail = patch[h//2-10:h//2+10, w//2-10:w//2+10]
    if (score < .66 or score - float(corr.max()) < .045
            or detail.std((0, 1)).max() < 1 or max(bias) > 23
            or cv2.absdiff(patch, ref).mean() > 25):
        raise ValueError(f'Unexpected tool appearance {name}')
    return [u+a-search, v+b-search], round(score,4)


def triangulate(name, pixels):
    z = FEATURES[name][0]
    fit = least_squares(lambda p: (project(p) - pixels).ravel(), [.5,0,z])
    if not fit.success or np.linalg.norm(fit.fun) > 5 or abs(fit.x[2]-z) > .016:
        raise ValueError(f'Inconsistent {name} stereo match')
    return fit.x


@lru_cache(maxsize=2)
def nominal(name):
    # Same handle annotation and triangulation as the original draw.
    return triangulate(name, [a[:2] for a in FEATURES[name][1:]])


# Each view sees a different corner of the floor-level front lip.
# The far rim overlaps stationary furniture and the neighboring bin.
LIP = ((546,450,20,20), (526,349,18,24))


def lip_shift(pair, handle_shift):
    points, deltas, scores = [], [], []
    for i, (x, y, rx, ry) in enumerate(LIP):
        span = 38
        w, h = rx + span, ry + span
        patch = cv2.cvtColor(pair[i][y-h:y+h,x-w:x+w], cv2.COLOR_BGR2GRAY)
        ref = reference('lip', i)[:,:,0]
        corr = cv2.matchTemplate(patch, ref, cv2.TM_CCOEFF_NORMED)
        # The adjacent bin has a parallel edge. Use both handles to
        # predict a local search window in each view before peak selection.
        ray = AXES[i].apply([(x-639.5)/500, (359.5-y)/500, -1.])
        corner = ORIGINS[i] + ray*(.005-ORIGINS[i,2])/ray[2]
        points.append(corner)
        dx,dy = project(corner + [*handle_shift,0])[i] - [x,y]
        j,k = np.ogrid[-span:span+1, -span:span+1]
        corr[(j-dy)**2 + (k-dx)**2 > 10**2] = -1
        _, score, _, (u,v) = cv2.minMaxLoc(corr)
        if score < .90 or np.hypot(u-span-dx, v-span-dy) > 5:
            raise ValueError('Unclear front lip')
        deltas.append([u-span, v-span])
        scores.append(round(score,4))

    def error(d):
        offsets = [project(p + [*d,0])[i] - project(p)[i] for i,p in enumerate(points)]
        return np.subtract(offsets, deltas).ravel()

    fit = least_squares(error, [0.,0.])
    if not fit.success or np.linalg.norm(fit.fun) > 3 or np.linalg.norm(fit.x) > .05:
        raise ValueError('Inconsistent front lip motion')
    return fit.x, deltas, scores


def observe(images):
    rgb, swapped = shoulders(images)
    pair = [cv2.cvtColor(im,cv2.COLOR_RGB2BGR) for im in rgb]
    for i, frame in enumerate(pair):
        if not home_view(frame,i):
            raise ValueError('Unrecognized home camera')
    return pair, swapped


def plan(prompt, images):
    """Return visual diagnostics and an iterator. ValueError requests fallback."""
    if not isinstance(prompt,str) or prompt not in ROUTES:
        raise ValueError('Unsupported instruction')
    pair, swapped = observe(images)
    landmarks, scores = {}, {}

    for name in FEATURES:
        pixels, conf = zip(*(peak(pair, name, i) for i in range(2)))
        landmarks[name] = triangulate(name, pixels)
        scores[name] = list(conf)
    handle_shift = np.mean([p[:2]-nominal(n)[:2] for n,p in landmarks.items()],axis=0)
    shift, pixels, scores['lip'] = lip_shift(pair, handle_shift)
    # Handles settle vertically after reset. Check both XY translations
    # against the rigid front edge before placing a finger near the wall.
    for name, pos in landmarks.items():
        if np.linalg.norm(pos[:2] - nominal(name)[:2] - shift) > .010:
            raise ValueError('Handles and front lip disagree')
    center = (nominal('red')[:2] + nominal('handle')[:2]) / 2 + shift
    return dict(swapped=swapped, seconds=240, scores=scores,
                landmarks={n:p.tolist() for n,p in landmarks.items()},
                lip_pixels=pixels, translation=shift.tolist()), hammers(center)


def ease(count):
    t = np.arange(1, count+1) / count
    return t*t*(3 - 2*t)


def strokes(points, seconds):
    """Interpolate Cartesian poses and stock tool-frame rotations at 15 Hz."""
    pos, orientation = HOME, ROTATION
    used = 0
    for phase, end, hand, grip, ticks in points:
        rotations = Slerp([0, 1], Rotation.from_matrix([orientation, hand]))
        for t in ease(ticks):
            yield phase, pos + t*(end-pos), rotations(t).as_matrix(), grip
        used += ticks
        pos, orientation = end, hand
    for _ in range(seconds*15-used):
        yield 'settle', pos, orientation, 0


def hammers(center):
    """Clear the bundled heads, leaving room on the table for each draw."""
    moves = []
    for index, (lateral, aperture) in enumerate(((.049, 0.), (.043, .48), (.070, .32))):
        def point(dx, height, pitch, grip=aperture, side=lateral):
            hand = Rotation.from_euler('y', pitch, degrees=True).as_matrix() @ ROTATION
            tip = np.r_[center + [dx, side], height]
            return tip - .149*hand[:, 2], hand, grip

        # Keep the first hook towards the open side as the bin approaches
        # the outer table edge. The arm can ride up on the other heads.
        sweep_side = min(lateral, .250-center[1]) if index == 0 else lateral
        hook_side = min(lateral, .242-center[1]) if index == 0 else lateral
        moves.extend([
            ('align', *point(.240, .246, -22), 43),
            ('reach', *point(.374, .203, -40), 30),
            ('descend', *point(.374, .034, -39), 35),
            ('sweep', *point(.267, .036, -15, side=sweep_side), 21),
            ('scoop', *point(.187, .053 if index == 0 else .069, 0, side=hook_side), 16),
            ('draw', *point(.102, .076 if index == 0 else .094, 11, side=hook_side), 16),
            ('clear', *point(-.012, .080 if index == 0 else .092, 9, side=hook_side), 18),
        ])
        if index == 0:
            # One finger hooks the blue head. Guide it sideways before
            # the other handles can drive it over the near table edge.
            moves.extend([
                ('turn', *point(-.034, .052, 9, side=-.003), 14),
                ('slide', *point(-.018, .035, 4, side=-.145), 23),
                ('release', *point(.013, .054, 0, 0., -.150), 10),
                ('retreat', *point(.015, .235, 0, 0., -.150), 25),
            ])
        else:
            # Open just beyond the lip and lift vertically off the tools.
            moves.extend([
                ('lower', *point(-.029, .062, 7), 12),
                ('release', *point(-.029, .076, 5, 0.), 10),
                ('retreat', *point(-.021, .255, 0, 0.), 26),
            ])
    # The wood handle can reach the table while its head is still caught
    # on the inner side of the bin. Draw along that wall with the fingers
    # almost closed. Ease off behind the head before opening at clearance.
    moves.extend([
        ('align', *point(.218, .237, -19, .90, .019), 36),
        ('reach', *point(.310, .195, -26, .90, .010), 22),
        ('descend', *point(.310, .043, -26, .90, .010), 31),
        ('sweep', *point(.249, .055, -19, .90, -.001), 17),
        ('scoop', *point(.165, .077, -5, .90, -.001), 21),
        # Guide a propped head toward clear table beside the bundle.
        # Back off along the push before opening so the pads cannot
        # lift the handle again as the hand withdraws.
        ('draw', *point(.085, .092, 6, .90, .036), 21),
        ('clear', *point(.022, .090, 5, .90, .105), 19),
        ('place', *point(-.014, .042, 3, .90, .146), 17),
        ('free', *point(.024, .077, 0, .90, .119), 13),
        ('release', *point(.024, .195, 0, 0., .119), 19),
        ('retreat', *point(-.048, .248, 0, 0., .043), 22),
    ])
    return strokes(moves, 240)
