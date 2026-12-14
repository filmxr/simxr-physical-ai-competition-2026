"""One-shot tabletop packing from two shoulder views. No simulator dependency."""
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

HERE = Path(__file__).parent
SINGLE = 'Put the canned food in the grey bin'
BBQ = 'Put the red BBQ sauce bottles in the grey bin'
ROUTES = frozenset((SINGLE, BBQ))

# RoboLab calibration. All translations are in metres, in the DROID base frame.
AXES = Rotation.from_quat([[-.195, .399, .805, -.393], [.399, -.195, -.393, .805]])
ORIGINS = np.array([[.05, .57, .66], [.05, -.57, .66]])
ROTATION = np.array([[0., -1., 0.], [-1., 0., 0.], [0., 0., -1.]])
HOME = np.array([.3597, 0., .47177])

# Image annotations in the 1280x720 home views and expected visual heights.
# Mark the tray opening, tuna lid and two bottle bodies.
LANDMARKS = {
    'lying': ((893, 376), (619, 544), .032),
    'standing': ((826, 311), (728, 459), .064),
    'small': ((739, 403), (541, 402), .034),
    'tray': ((595, 426), (453, 304), .120),
}
# Patch centres relative to the landmarks. Use the near edge of the tray
# to avoid the occluding wrist.
PATCH_SHIFT = {
    # Keep the left patch on the label, clear of the fixed table edge.
    'lying': ((1, 2), (6, 0)),
    'standing': ((-1, 5), (2, -9)),
    'small': ((0, 4), (2, 0)),
    'tray': ((21, 66), (-52, 62)),
}


def shoulders(images):
    """Sort by the bright arm base in opposite lower corners at home."""
    try:
        pair = tuple(np.asarray(im) for im in images)
    except TypeError as exc:
        raise ValueError('Expected two shoulder images') from exc
    if len(pair) != 2 or any(im.shape != (720, 1280, 3) or im.dtype != np.uint8 for im in pair):
        raise ValueError('Expected two RGB uint8 shoulder views at 1280x720')
    a, b = [v[600:700, 1100:1200].mean() - v[600:700, 150:300].mean() for v in pair]
    if a > 20 and b < -20:
        return pair, False
    if b > 20 and a < -20:
        return pair[::-1], True
    raise ValueError('Ambiguous shoulder pair')


def project(point):
    rays = AXES.inv().apply(point - ORIGINS)
    return rays[:, :2] * [-500, 500] / rays[:, 2:] + [639.5, 359.5]


@lru_cache(maxsize=2 * len(LANDMARKS))
def reference(name, index):
    image = cv2.imread(str(HERE / f'{name}{index}.png'))
    if image is None:
        raise ValueError(f'Missing visual reference for {name}')
    return image


def match(pair, name):
    """Find an isolated peak in each view, then check stereo reprojection."""
    pixels, scores = [], []
    search = 48
    for i, (u, v) in enumerate(LANDMARKS[name][:2]):
        ref = reference(name, i)
        h, w = ref.shape[:2]
        dx, dy = PATCH_SHIFT[name][i]
        x, y = u + dx - w//2 - search, v + dy - h//2 - search
        region = pair[i][y:y+h+2*search, x:x+w+2*search]
        corr = cv2.matchTemplate(region, ref, cv2.TM_CCOEFF_NORMED)
        _, score, _, (a, b) = cv2.minMaxLoc(corr)
        radius = 24 if name == 'tray' else 13
        cv2.circle(corr, (a, b), radius, -1, -1)
        if score < .56 or score - float(corr.max()) < .04:
            raise ValueError(f'Unclear {name} view {i} ({score:.3f}/{corr.max():.3f})')
        scores.append(round(score, 4))
        pixels.append([u+a-search, v+b-search])

    z = LANDMARKS[name][2]
    fit = least_squares(lambda p: (project(p) - pixels).ravel(), [.5, 0, z])
    dz = abs(fit.x[2]-z)
    if not fit.success or np.linalg.norm(fit.fun) > 6 or dz > .015:
        raise ValueError(f'Inconsistent {name} stereo match')
    return fit.x, scores


def plan(prompt, images):
    """Return visual diagnostics and an iterator of 15 Hz eef_frame commands.

    Supply two RGB uint8 shoulder images in either order. ValueError means
    the instruction or the camera evidence cannot support this controller.
    """
    if not isinstance(prompt, str) or prompt not in ROUTES:
        raise ValueError('Unsupported packing instruction')
    rgb, swapped = shoulders(images)
    pair = [cv2.cvtColor(im, cv2.COLOR_RGB2BGR) for im in rgb]
    landmarks, scores = {}, {}

    def see(name):
        p, scores[name] = match(pair, name)
        landmarks[name] = p.tolist()
        return p[:2]

    # Each entry gives the visual name, grasp XY, mount height during
    # closing, yaw in degrees, bin-relative destination in base XY, and release height.
    goal = see('tray')
    if prompt == SINGLE:
        picks = [('small', see('small'), .158, 0, goal, .277)]
        seconds = 60
    else:
        picks = [
            ('lying', see('lying'), .166, -4, goal + [-.045, .047], .296),
            ('standing', see('standing'), .216, 25, goal + [.062, -.035], .320),
        ]
        seconds = 90

    info = dict(swapped=swapped, landmarks=landmarks, scores=scores,
                items=[p[0] for p in picks], goals=[p[4].tolist() for p in picks])
    return info, trajectory(picks, seconds)


def trajectory(picks, seconds):
    """Vertical pinches with a short pause at depth to let the arm catch up."""
    last = np.r_[HOME, 0.]
    used = 0
    for name, pick, z, yaw, goal, release in picks:
        align = max(34, int(np.linalg.norm(last[:2] - pick)*88))
        transfer = max(40, int(np.linalg.norm(pick - goal)*96))
        phases = [
            ('align', pick, .412, 0, align),
            ('descend', pick, z, 0, 32),
            ('seat', pick, z, 0, 5),
            ('close', pick, z, 1, 11),
            ('lift', pick, .416, 1, 33),
            ('transfer', goal, .416, 1, transfer),
            ('lower', goal, release, 1, 19),
            ('release', goal, release, 0, 8),
            ('retreat', goal, .410, 0, 17),
        ]
        for phase, xy, height, grip, ticks in phases:
            end = np.r_[xy, height, yaw]
            for t in np.arange(1, ticks+1)/ticks:
                cmd = last + (end-last)*t*t*(3-2*t)
                rotation = Rotation.from_euler('z', cmd[3], degrees=True).as_matrix() @ ROTATION
                yield name+'_'+phase, cmd[:3], rotation, grip
            last = end
            used += ticks
    for _ in range(seconds*15-used):
        yield 'settle', last[:3].copy(), rotation.copy(), 0
