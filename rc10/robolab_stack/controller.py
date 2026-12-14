"""One-shot stacking from home-pose shoulder RGB, yielding DROID eef_frame commands."""
from functools import lru_cache
from itertools import product
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

HERE = Path(__file__).parent
RUBIK = 'Stack the rubiks cubes in a tower'
BLOCKS = 'Stack the blocks into a tower'
ROUTES = frozenset((RUBIK, BLOCKS))

# Same calibrated shoulders and DROID home transform as the cube placement policy.
AXES = Rotation.from_quat([[-.195, .399, .805, -.393], [.399, -.195, -.393, .805]])
ORIGINS = np.array([[.05, .57, .66], [.05, -.57, .66]])
ROTATION = np.array([[0., -1., 0.], [-1., 0., 0.], [0., 0., -1.]])
HOME = np.array([.3597, 0., .47177])

# Hand-marked visible centers of the distinct face patterns. The third
# number is the nominal center height above the base plane, in metres.
LANDMARKS = {
    'orange': ((725, 408), (532, 395), .032),
    'white': ((824, 416), (527, 469), .032),
    'blue_top': ((690, 477), (444, 384), .032),
}
HUES = {'red': (2, 9), 'blue': (120, 14), 'green': (60, 17), 'yellow': (30, 7)}
BLOCK_CORNERS = np.array(list(product((-.0235, .0235), repeat=3)))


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
def home_reference():
    patch = cv2.imread(str(HERE / 'gripper.png'))
    if patch is None or patch.shape != (96, 40, 3):
        raise ValueError('Missing home pose reference')
    return cv2.cvtColor(patch, cv2.COLOR_BGR2RGB).reshape(2, -1)


def shoulders(images):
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
        sig = studio_edges(rgb).ravel().astype(float)
        if sig.std() < 15:
            raise ValueError('Insufficient scene detail')
        similarity = np.corrcoef(np.vstack((sig, studio_reference())))[0, 1:]
        if similarity[i] < .85 or similarity[i] - similarity[1-i] < .23:
            raise ValueError('Unrecognized studio view')
        patch = home_patch(rgb, i).ravel()
        if patch.std() < 10 or np.corrcoef(patch, home_reference()[i])[0, 1] < .80:
            raise ValueError('Gripper is not at home')
    return ordered, swapped


def project(point):
    rays = AXES.inv().apply(point - ORIGINS)
    return rays[:, :2] * [-500, 500] / rays[:, 2:] + [639.5, 359.5]


@lru_cache(maxsize=2 * len(LANDMARKS))
def reference(name, index):
    image = cv2.imread(str(HERE / f'{name}{index}.png'))
    if image is None:
        raise ValueError(f'Missing visual reference for {name}')
    return image


def triangulate(pixels, z, name):
    fit = least_squares(lambda p: (project(p) - pixels).ravel(), [.5, 0, z])
    if not fit.success or np.linalg.norm(fit.fun) > 4 or abs(fit.x[2]-z) > .010:
        raise ValueError(f'Inconsistent {name} stereo match')
    return fit.x


def block(pair, name):
    """Triangulate a unique saturated block and verify its two projected outlines."""
    hue, tolerance = HUES[name]
    pixels, masks, scores = [], [], []
    for i, x in enumerate((570, 310)):
        roi = pair[i][310:550, x:x+380]
        h, s, v = cv2.split(cv2.cvtColor(roi, cv2.COLOR_BGR2HSV))
        distance = abs((h.astype(np.int16) - hue + 90) % 180 - 90)
        mask = ((distance < tolerance) & (s > 145) & (v > 15)).astype(np.uint8)
        _, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
        candidates = np.flatnonzero(stats[1:, cv2.CC_STAT_AREA] >= 240) + 1
        if len(candidates) != 1:
            raise ValueError(f'Missing or ambiguous {name} block')
        index = candidates[0]
        pixels.append(centers[index] + [x, 310])
        masks.append(labels == index)
    point = triangulate(pixels, .026, name)
    corners = np.array([project(point + offset) for offset in BLOCK_CORNERS])
    for i, x in enumerate((570, 310)):
        outline = np.rint(corners[:, i] - [x, 310]).astype(np.int32)
        expected = np.zeros(masks[i].shape, np.uint8)
        cv2.fillConvexPoly(expected, cv2.convexHull(outline), 1)
        overlap = (masks[i] & expected).sum() / (masks[i] | expected).sum()
        if overlap < .70:
            raise ValueError(f'Inconsistent {name} silhouette')
        scores.append(round(float(overlap), 4))
    return point, scores


def match(pair, name):
    """Find an isolated peak in each view, then check stereo reprojection."""
    pixels, scores = [], []
    search = 48
    for i, (u, v) in enumerate(LANDMARKS[name][:2]):
        ref = reference(name, i)
        h, w = ref.shape[:2]
        x, y = u - w//2 - search, v - h//2 - search
        region = pair[i][y:y+h+2*search, x:x+w+2*search]
        corr = cv2.matchTemplate(region, ref, cv2.TM_CCOEFF_NORMED)
        _, score, _, (a, b) = cv2.minMaxLoc(corr)
        radius = 14
        cv2.circle(corr, (a, b), radius, -1, -1)
        if score < .74 or score - float(corr.max()) < .04:
            raise ValueError(f'Unclear {name} view {i} ({score:.3f}/{corr.max():.3f})')
        scores.append(round(score, 4))
        pixels.append([u+a-search, v+b-search])

    return triangulate(pixels, LANDMARKS[name][2], name), scores


def plan(prompt, images):
    """Use only the literal prompt and two RGB arrays in either camera order."""
    if not isinstance(prompt, str) or prompt not in ROUTES:
        raise ValueError('Unsupported stack instruction')
    rgb, swapped = shoulders(images)
    pair = [cv2.cvtColor(im, cv2.COLOR_RGB2BGR) for im in rgb]
    landmarks, scores = {}, {}

    def see(name):
        locate = block if prompt == BLOCKS else match
        p, scores[name] = locate(pair, name)
        if not (.30 < p[0] < .56 and abs(p[1]) < .26):
            raise ValueError('Outside stacking workspace')
        if any(np.linalg.norm(p[:2] - q[:2]) < .095 for q in landmarks.values()):
            raise ValueError('Insufficient clearance between pieces')
        landmarks[name] = p.tolist()
        return p[:2]

    if prompt == RUBIK:
        # The cube patterns determine the grasp angles. Square each load to
        # the orange-top center cube before lowering it onto the stack.
        base = see('orange')
        picks = [('white', see('white'), 33.5), ('blue_top', see('blue_top'), 27.)]
        grasp, side, seconds = .174, .057, 60
    else:
        # Remove the closest neighbor first so the open fingers and the
        # carried loads stay clear of it on subsequent approaches.
        base = see('blue')
        picks = [(name, see(name), 0.) for name in ('yellow', 'green', 'red')]
        grasp, side, seconds = .168, .047, 90
    info = dict(swapped=swapped, landmarks=landmarks, scores=scores,
                items=[p[0] for p in picks], goals=[base.tolist() for _ in picks])
    return info, trajectory(picks, base, grasp, side, seconds)


def trajectory(picks, base, grasp, side, seconds):
    """Move vertically to clear the stack, then translate and turn in free space."""
    last = np.r_[HOME, 0.]
    used = 0
    for level, (_, pick, yaw) in enumerate(picks, 1):
        # A small gap allows the pads to disengage before landing.
        release = grasp + level * side + .006
        phases = [
            ('align', pick, .380, yaw, 0, 27),
            ('descend', pick, grasp, yaw, 0, 30),
            ('close', pick, grasp, yaw, 1, 11),
            ('lift', pick, .389, yaw, 1, 30),
            ('transfer', base, .389, 0., 1, 35),
            ('lower', base, release, 0., 1, 25),
            ('release', base, release, 0., 0, 10),
            ('retreat', base, .389, 0., 0, 20),
        ]
        for phase, xy, height, angle, grip, ticks in phases:
            end = np.r_[xy, height, angle]
            for t in np.arange(1, ticks+1)/ticks:
                cmd = last + (end-last)*t*t*(3-2*t)
                rotation = Rotation.from_euler('z', cmd[3], degrees=True).as_matrix() @ ROTATION
                yield phase, cmd[:3], rotation, grip
            last = end
            used += ticks
    for _ in range(seconds*15-used):
        yield 'settle', last[:3].copy(), rotation.copy(), 0
