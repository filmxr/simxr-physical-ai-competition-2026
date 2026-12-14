"""Home-view RGB control for RoboLab. Poses are native DROID eef_frame targets."""
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp

HERE = Path(__file__).parent
JUG = 'Stand the jug upright'
KEYBOARD = 'Take the keyboard out of the bin and put it on the table'
SCENES = {JUG: 'jug', KEYBOARD: 'keyboard'}
ROUTES = frozenset(SCENES)

# Same calibrated shoulders and DROID home transform as the cube placement policy.
AXES = Rotation.from_quat([[-.195, .399, .805, -.393], [.399, -.195, -.393, .805]])
ORIGINS = np.array([[.05, .57, .66], [.05, -.57, .66]])
ROTATION = np.array([[0., -1., 0.], [-1., 0., 0.], [0., 0., -1.]])
HOME = np.array([.3597, 0., .47177])

# Annotated shoulder landmarks and local crops. Point coordinates use
# 1280x720 RGB. Patches can be asymmetric about a partly hidden axis.
# (nominal height, peak radius, (u, v, left, top, width, height) per camera)
MARKS = {
    'edge': (.209, 20, (644, 299, 622, 281, 81, 45), (558, 264, 518, 249, 86, 66)),
    'keys': (.071, 22, (768, 328, 691, 300, 88, 36), (650, 397, 612, 358, 101, 100)),
    'lip': (.111, 16, (890, 352, 837, 314, 63, 59), (592, 489, 564, 453, 67, 61)),
    'base': (.065, 20, (608, 579, 545, 516, 123, 98), (349, 348, 328, 307, 74, 77)),
    'neck': (.065, 17, (594, 431, 556, 399, 80, 72), (480, 322, 411, 307, 55, 55)),
}


def studio_edges(rgb):
    """Keep the top and bottom room strips, well outside the manipulation area."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    small = cv2.resize(gray, (32, 18), interpolation=cv2.INTER_AREA)
    return np.vstack((small[:5], small[-4:]))


@lru_cache(maxsize=1)
def studio_reference():
    edges = cv2.imread(str(HERE / 'studio.png'), cv2.IMREAD_GRAYSCALE)
    if edges is None or edges.shape != (18, 32):
        raise ValueError('Missing studio reference')
    return edges.reshape(2, -1).astype(float)


def home_patch(rgb, i):
    """Image of the open gripper, cropped above the tabletop in each shoulder."""
    x = (780, 378)[i]
    return cv2.resize(rgb[170:314, x:x+120], (40, 48), interpolation=cv2.INTER_AREA)


@lru_cache(maxsize=1)
def home_reference(key):
    patch = cv2.imread(str(HERE / f'{key}_hand.png'))
    if patch is None or patch.shape != (96, 40, 3):
        raise ValueError('Missing home pose reference')
    return cv2.cvtColor(patch, cv2.COLOR_BGR2RGB).reshape(2, -1)


def shoulders(images, key):
    """Sort by the bright arm base in opposite lower corners at home."""
    try:
        pair = tuple(np.asarray(im) for im in images)
    except TypeError as exc:
        raise ValueError('Expected two shoulder images') from exc
    if len(pair) != 2 or any(im.shape != (720, 1280, 3) or im.dtype != np.uint8 for im in pair):
        raise ValueError('Expected two RGB uint8 shoulder views at 1280x720')
    a, b = [v[600:700, 1100:1200].mean() - v[600:700, 150:300].mean() for v in pair]
    if not ((a > 20 and b < -20) or (b > 20 and a < -20)):
        raise ValueError('Ambiguous shoulder pair')
    swapped = bool(b > 20)
    ordered = pair[::-1] if swapped else pair
    for i, rgb in enumerate(ordered):
        # Both home views include the warm wood surface below the gripper.
        table = rgb[305:560, 315:880]
        if table[:, :, 0].mean() - table[:, :, 2].mean() < 15:
            raise ValueError('Missing calibrated RGB tabletop')
        sig = studio_edges(rgb).ravel().astype(float)
        if sig.std() < 15:
            raise ValueError('Insufficient scene detail')
        similarity = np.corrcoef(np.vstack((sig, studio_reference())))[0, 1:]
        if similarity[i] < .85 or similarity[i] - similarity[1-i] < .23:
            raise ValueError('Unrecognized studio view')
        patch = home_patch(rgb, i).ravel()
        if patch.std() < 10 or np.corrcoef(patch, home_reference(key)[i])[0, 1] < .80:
            raise ValueError('Gripper is not at home')
    return ordered, swapped


def project(point):
    rays = AXES.inv().apply(point - ORIGINS)
    return rays[:, :2] * [-500, 500] / rays[:, 2:] + [639.5, 359.5]


@lru_cache(maxsize=None)
def reference(name, i):
    patch = cv2.imread(str(HERE / f'{name}{i}.png'))
    w, h = MARKS[name][2+i][-2:]
    if patch is None or patch.shape != (h, w, 3):
        raise ValueError(f'Missing {name} reference')
    return patch


def locate(pair, name):
    """Match both views independently and test their geometric agreement."""
    z, radius, *views = MARKS[name]
    pixels, scores = [], []
    search = 42
    for i, (u, v, x, y, w, h) in enumerate(views):
        ref = reference(name, i)
        roi = pair[i][y-search:y+h+search, x-search:x+w+search]
        corr = cv2.matchTemplate(roi, ref, cv2.TM_CCOEFF_NORMED)
        _, best, _, (dx, dy) = cv2.minMaxLoc(corr)
        cv2.circle(corr, (dx, dy), radius, -1, -1)
        if best < .66 or best - float(corr.max()) < .045:
            raise ValueError(f'Unclear {name} view {i} ({best:.3f}/{corr.max():.3f})')
        patch = roi[dy:dy+h, dx:dx+w]
        if cv2.absdiff(patch, ref).mean() > 25 or np.max(abs(patch.mean((0, 1))-ref.mean((0, 1)))) > 23:
            raise ValueError(f'Unexpected {name} appearance')
        detail = patch[h//2-10:h//2+10, w//2-10:w//2+10]
        if detail.std((0, 1)).max() < 1:
            raise ValueError(f'Obscured {name} view {i}')
        scores.append(round(best, 4))
        pixels.append([u+dx-search, v+dy-search])
    fit = least_squares(lambda p: (project(p) - pixels).ravel(), [.5, 0, z])
    if not fit.success or np.linalg.norm(fit.fun) > 5 or abs(fit.x[2]-z) > .016:
        raise ValueError(f'Inconsistent {name} stereo match')
    return fit.x, scores


def plan(prompt, images):
    """Return visual diagnostics and an iterator of (phase, xyz, rotation, grip)."""
    if not isinstance(prompt, str) or prompt not in ROUTES:
        raise ValueError('Unsupported instruction')
    rgb, swapped = shoulders(images, SCENES[prompt])
    pair = [cv2.cvtColor(im, cv2.COLOR_RGB2BGR) for im in rgb]
    landmarks, scores = {}, {}

    def see(name):
        point, scores[name] = locate(pair, name)
        landmarks[name] = point.tolist()
        return point[:2]

    info = dict(swapped=swapped, landmarks=landmarks, scores=scores)
    if prompt == KEYBOARD:
        # The raised edge moves as the board settles. The near corner of
        # the bin independently checks that both cameras see the same reset.
        edge, keys, lip = see('edge'), see('keys'), see('lip')
        offset = keys - lip
        if not (.200 < offset[0] < .25 and .05 < offset[1] < .095):
            raise ValueError('Keyboard and bin do not align')
        axis = edge - keys
        yaw = np.arctan2(-axis[0], axis[1])
        if not (.25 < np.linalg.norm(axis) < .37 and -23 < np.degrees(yaw) < -3
                and .58 < edge[0] < .708 and .03 < edge[1] < .145):
            raise ValueError('Inconsistent sloping keyboard')
        return info, keyboard(edge, yaw, lip)
    base, neck = see('base'), see('neck')
    axis = neck - base
    length = np.linalg.norm(axis)
    yaw = np.arctan2(axis[1], axis[0])
    if not (.242 < length < .279 and -37 < np.degrees(yaw) < -24
            and .28 < base[0] < .39 and .34 < base[1] < .45):
        raise ValueError('Inconsistent tipped jug')
    return info, jug(base, yaw)


def ease(count):
    t = np.arange(1, count+1) / count
    return t*t*(3 - 2*t)


def jug(base, yaw):
    """Pinch the narrow neck and guide the base through a quarter turn."""
    heading = Rotation.from_euler('z', yaw).as_matrix()
    origin = np.r_[base, 0.]
    hand = heading @ ROTATION
    start = origin + heading @ [.257, 0., .195]
    above = start.copy()
    above[2] = .37
    # Pass the neighboring upright jug at full clearance before descending.
    clear = above + [-.058, .047, .096]
    for t in ease(39):
        yield 'clear', HOME + t*(clear-HOME), Rotation.from_euler('z', t*yaw).as_matrix() @ ROTATION, 0
    for t in ease(19):
        yield 'align', clear + t*(above-clear), hand, 0
    for t in ease(29):
        yield 'descend', above + t*(start-above), hand, 0
    for _ in range(12):
        yield 'close', start, hand, 1
    # The lower edge rolls on the table. Follow it with the pinch center
    # while tilting the wrist to clear the shoulder of the jug.
    for t in ease(67):
        a = t*np.pi/2
        pitch = a*.85
        x = .257*np.cos(a) + .064*np.sin(a) - .131*np.sin(pitch)
        z = .257*np.sin(a) + .064*np.cos(a) + .131*np.cos(pitch)
        xyz = origin + heading @ [x, 0., z]
        hand = heading @ Rotation.from_euler('y', -pitch).as_matrix() @ ROTATION
        yield 'turn', xyz, hand, 1
    for _ in range(7):
        yield 'steady', xyz, hand, 1
    for _ in range(12):
        yield 'release', xyz, hand, 0
    for t in ease(20):
        end = xyz + [0., 0., .102*t]
        yield 'retreat', end, hand, 0
    for _ in range(900-205):
        yield 'settle', end, hand, 0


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


def keyboard(edge, yaw, lip):
    """Slide the lower pad under the exposed corner, then pinch the thickness."""
    def frame(angle, pitch):
        board = Rotation.from_euler('z', angle) * Rotation.from_euler('x', pitch, degrees=True)
        jaw = board.apply([0., 0., 1.])
        reach = board.apply([.799, -.602, 0.])
        reach /= np.linalg.norm(reach)
        hand = np.column_stack((jaw, np.cross(reach, jaw), reach))
        return board, hand

    board, hand = frame(yaw, 26)
    pick = np.r_[edge, .201] + board.apply([-.031, -.030, 0.])
    wrist = pick - .132*hand[:, 2]
    outside = wrist - .079*hand[:, 2]
    # Turn away from the long side of the bin while pulling the low end
    # over the lip. Let it down in the strip between the rim and the cup.
    # With a longer reach, raising the end of the transfer is too late.
    # Level the held board above the bin before yawing across its side.
    extended = lip[0] > HOME[0]
    clearance = []
    if extended:
        _, flat = frame(yaw, 12)
        clearance.append(('level', wrist + [-.012, .049, .210], flat, 1, 23))
    _, halfway = frame(.204, 12 if extended else 22)
    _, final = frame(1.018, 13)
    corner = pick + [-.152, .205, 0.]
    # Keep the drop in the open strip next to the cup as the bin shifts.
    if extended:
        corner[0] = min(corner[0], .461)
        corner[1] = max(corner[1], .291)
    midway = pick + [-.014, .124, .170] - .132*halfway[:, 2]
    if extended:
        midway[2] = .425
    goal = corner - .132*final[:, 2]
    goal[2] = .142
    high = goal + [0., 0., .228 if extended else .161]
    return strokes([
        ('align', outside + [0., 0., .098], hand, 0, 52),
        ('descend', outside, hand, 0, 22),
        ('insert', wrist, hand, 0, 20),
        ('close', wrist, hand, 1, 13),
        ('lift', wrist + [0., .035, .141], hand, 1, 27),
        *clearance,
        ('draw', midway, halfway, 1, 29),
        ('transfer', high, final, 1, 45),
        ('lower', goal, final, 1, 34 if extended else 26),
        ('release', goal, final, 0, 10),
        ('retreat', goal - .048*final[:, 2] + [0., .055, .068], final, 0, 21),
    ], 60)
