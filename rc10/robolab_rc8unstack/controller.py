"""Standard tower disassembly. Two open-home RGB views in either order."""
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

HERE = Path(__file__).parent
PROMPT = 'Unstack the rubiks cube tower'
ROUTES = frozenset([PROMPT])
SECONDS = 90

# Shoulder calibration and tool convention shared with robolab_stack.
AXES = Rotation.from_quat([[-.195, .399, .805, -.393], [.399, -.195, -.393, .805]])
ORIGINS = np.array([[.05, .57, .66], [.05, -.57, .66]])
ROTATION = np.array([[0., -1., 0.], [-1., 0., 0.], [0., 0., -1.]])
HOME = np.array([.3597, 0., .47177])

# Crop bounds in the two calibrated views. Only the tower may translate.
CROPS = {
    'hand': ((785, 160, 892, 308), (386, 160, 488, 308)),
    'rim': ((792, 310, 960, 380), (535, 394, 733, 522)),
    'bowl': ((656, 380, 761, 470), (426, 333, 517, 400)),
    'tower': ((689, 277, 736, 371), (564, 286, 619, 375)),
}
# Projected geometric centers from fitting the sticker grids, top to bottom.
# For each level, localize the visible sticker patch within the tower match.
LEVELS = (
    (((715.83, 300.95), (584.57, 310.40)), .192, 36., ((9, 0, 45, 40), (1, 0, 38, 46))),
    (((711.53, 321.11), (596.60, 334.70)), .135, 13., ((1, 36, 39, 67), (11, 40, 54, 69))),
    (((712.71, 348.65), (594.89, 363.08)), .078, 22., ((4, 65, 36, 94), (10, 68, 38, 88))),
)
LANDINGS = ((.300, -.011), (.431, -.035))


def edges(rgb):
    small = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (32, 18), interpolation=cv2.INTER_AREA)
    return np.vstack((small[:5], small[-4:]))


@lru_cache(maxsize=10)
def reference(name, i):
    mode = cv2.IMREAD_GRAYSCALE if name == 'room' else cv2.IMREAD_COLOR
    ref = cv2.imread(str(HERE / f'{name}{i}.png'), mode)
    if ref is None:
        raise ValueError('Missing visual reference')
    return ref if name == 'room' else cv2.cvtColor(ref, cv2.COLOR_BGR2RGB)


def shoulders(images):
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
    if not ((a > 20 and b < -20) or (b > 20 and a < -20)):
        raise ValueError('Ambiguous arm base')
    swapped = bool(b > 20)
    ordered = pair[::-1] if swapped else pair
    for i, image in enumerate(ordered):
        strip = edges(image).ravel()
        if strip.std() < 15:
            raise ValueError('Missing room detail')
        scores = np.corrcoef([strip, reference('room', 0).ravel(), reference('room', 1).ravel()])[0, 1:]
        if not (scores[i] > .85 and scores[i] - scores[1-i] > .23):
            raise ValueError('Incompatible studio or camera order')
        for name, minimum in (('hand', .80), ('bowl', .77), ('rim', .74)):
            x, y, u, v = CROPS[name][i]
            patch, ref = image[y:v, x:u], reference(name, i)
            if (cv2.matchTemplate(patch, ref, cv2.TM_CCOEFF_NORMED)[0, 0] < minimum
                    or cv2.absdiff(patch, ref).mean() > 25):
                raise ValueError(f'Unexpected {name} in shoulder {i}')
    return ordered, swapped


def project(point):
    rays = AXES.inv().apply(point - ORIGINS)
    return rays[:, :2] * [-500, 500] / rays[:, 2:] + [639.5, 359.5]


def locate(image, i):
    """Match the full stack, then independently refine the three sticker patches."""
    x, y, u, v = CROPS['tower'][i]
    ref = reference('tower', i)
    radius = 36
    search = image[y-radius:v+radius, x-radius:u+radius]
    corr = cv2.matchTemplate(search, ref, cv2.TM_CCOEFF_NORMED)
    _, score, _, (a, b) = cv2.minMaxLoc(corr)
    cv2.circle(corr, (a, b), 13, -1, -1)
    if score < .69 or score - corr.max() < .08:
        raise ValueError(f'Ambiguous tower in shoulder {i}')
    scores, pixels = [round(score, 4)], []
    dx, dy = a-radius, b-radius
    for level, (centers, _, _, windows) in enumerate(LEVELS):
        l, t, r, h = windows[i]
        patch = ref[t:h, l:r]
        sx, sy = x + dx + l - 4, y + dy + t - 4
        area = image[sy:sy+h-t+8, sx:sx+r-l+8]
        _, quality, _, (px, py) = cv2.minMaxLoc(cv2.matchTemplate(area, patch, cv2.TM_CCOEFF_NORMED))
        actual = area[py:py+h-t, px:px+r-l]
        # A small sliver of an occluded sticker grid can give a spurious
        # match. Demand texture across the interior of every face as well.
        contrast = actual[4:-4, 4:-4].std(axis=(0, 1)).max()
        if (contrast < 10 or quality < (.65, .56, .55)[level]
                or cv2.absdiff(actual, patch).mean() > 36):
            raise ValueError(f'Unclear level {level} in shoulder {i}')
        pixels.append(np.add(centers[i], [dx+px-4, dy+py-4]))
        scores.append(round(quality, 4))
    return pixels, scores


def plan(prompt, images):
    """Raise ValueError before yielding any motion if the scene is uncertain."""
    if not isinstance(prompt, str) or prompt != PROMPT:
        raise ValueError('Unsupported instruction')
    pair, swapped = shoulders(images)
    # The bin hides some of the second site on the right. Verify exposed
    # tabletop at both sites in the unobstructed left view.
    for xy in LANDINGS:
        x, y = np.rint(project([*xy, .046])[0]).astype(int)
        wood = pair[0][y-10:y+10, x-16:x+16]
        red, green, blue = wood.mean((0, 1))
        if red-green < 18 or green-blue < 9 or wood.std((0, 1)).max() > 30:
            raise ValueError('Unclear landing area')
    views, scores = zip(*(locate(image, i) for i, image in enumerate(pair)))
    points = []
    for pixels, (_, z, _, _) in zip(zip(*views), LEVELS):
        fit = least_squares(lambda p: (project(p) - pixels).ravel(), [.59, -.03, z])
        x, y, height = fit.x
        if (not fit.success or np.linalg.norm(fit.fun) > 3 or abs(height-z) > .009
                or not (.545 < x < .636 and -.062 < y < .030)):
            raise ValueError('Inconsistent stereo or unreachable stack')
        points.append(fit.x)
    top, mid, base = points
    if (np.linalg.norm((mid-top)[:2] - [.015, -.011]) > .011
            or np.linalg.norm((mid-base)[:2] - [.010, 0]) > .011):
        raise ValueError('Inconsistent tower geometry')
    info = dict(seconds=SECONDS, swapped=swapped, scores=list(scores),
                centers=np.array(points).tolist(), goals=[list(p) for p in LANDINGS])
    return info, trajectory(top[:2], mid[:2])


def trajectory(top, middle):
    """Pinch above the seam, lift clear, then square each cube to the table."""
    last = np.r_[HOME, 0.]
    used = 0
    for level, (pick, goal) in enumerate(zip((top, middle), LANDINGS)):
        yaw = LEVELS[level][2]
        grasp = .341 - .057*level
        phases = [
            ('align', pick, .415, yaw, 0, 34),
            ('descend', pick, grasp, yaw, 0, 24),
            ('close', pick, grasp, yaw, 1, 12),
            ('lift', pick, .415, yaw, 1, 24),
            ('transfer', goal, .415, 0., 1, 41),
            ('lower', goal, .233, 0., 1, 31),
            ('release', goal, .233, 0., 0, 11),
            ('retreat', goal, .415, 0., 0, 22),
        ]
        for phase, xy, height, angle, grip, ticks in phases:
            end = np.r_[xy, height, angle]
            for t in np.arange(1, ticks+1)/ticks:
                cmd = last + (end-last)*t*t*(3-2*t)
                rotation = Rotation.from_euler('z', cmd[3], degrees=True).as_matrix() @ ROTATION
                yield phase, cmd[:3], rotation, grip
            last = end
            used += ticks
    for _ in range(SECONDS*15-used):
        yield 'settle', last[:3].copy(), rotation.copy(), 0
