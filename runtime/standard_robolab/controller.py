"""One-shot shoulder RGB localization and open-loop DROID placement at 15 Hz."""
from pathlib import Path
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

HERE = Path(__file__).parent
AXES = Rotation.from_quat([[-.195,.399,.805,-.393],[.399,-.195,-.393,.805]])
ORIGINS = np.array([[.05,.57,.66],[.05,-.57,.66]])
# Pixel centers of the RGB crops, used only to bound the search windows.
REFERENCE = {'cube': [[794,387],[538,420]], 'bowl': [[708,421],[473,365]]}
OFFSETS = {
    'Put the rubiks cube behind the bowl': (.15, 0),
    'Put the rubiks cube in front of the bowl': (-.155, 0),
    'Put the rubiks cube to the left of the bowl': (0, .16),
    'Put the cube in the bowl': (0, 0),
}
# Row-major eef_frame rotation to append to each Cartesian translation.
ROTATION = ((0., -1., 0.), (-1., 0., 0.), (0., 0., -1.))


def shoulders(images):
    """The white robot base occupies opposite lower corners at the home pose."""
    try:
        pair = tuple(np.asarray(image) for image in images)
    except TypeError as exc:
        raise ValueError('Expected two shoulder images') from exc
    if len(pair) != 2 or any(v.shape != (720,1280,3) or v.dtype != np.uint8 for v in pair):
        raise ValueError('Expected two 1280x720 RGB uint8 shoulder images')
    a, b = [v[600:700,1100:1200].mean() - v[600:700,150:300].mean() for v in pair]
    if a > 20 and b < -20:
        return pair, False
    if b > 20 and a < -20:
        return pair[::-1], True
    raise ValueError('Ambiguous shoulder views')


def redness(bgr):
    # Suppress the light wood tabletop around the same red rim.
    return bgr[...,2].astype(np.float32) - 1.6 * bgr[...,1].astype(np.float32)


def project(point):
    rays = AXES.inv().apply(point - ORIGINS)
    return rays[:,:2] * [-500,500] / rays[:,2:]


def locate(images, name, low_table=False):
    centers = REFERENCE[name]
    matches, scores = [], []
    for i, (rgb, (u,v)) in enumerate(zip(images, centers, strict=True)):
        template = cv2.imread(str(HERE / f'{name}{i}.png'))
        patch = cv2.cvtColor(rgb[v-100:v+100,u-115:u+115], cv2.COLOR_RGB2BGR)
        if low_table and name == 'bowl':
            patch, template = redness(patch), redness(template)
        result = cv2.matchTemplate(patch, template, cv2.TM_CCOEFF_NORMED)
        _, score, _, peak = cv2.minMaxLoc(result)
        matches.append(np.array(peak) + np.array(template.shape[1::-1])/2 + [u-115,v-100])
        scores.append(round(score,3))
    if min(scores) < .55:
        raise ValueError(f'Weak {name} match')
    # Triangulate the visible center. The asset pivot is off-center.
    def residual(point):
        return (project(point) + [639.5,359.5] - matches).ravel()
    fit = least_squares(residual, [.45,0,.09])
    point = fit.x
    expected_z = (.030 if low_table else .077) + (.013 if name == 'bowl' else 0)
    if np.linalg.norm(fit.fun) > 6 or abs(point[2]-expected_z) > .017:
        raise ValueError(f'Inconsistent {name} stereo match')
    return point[:2], scores


def plan(prompt, images):
    if not isinstance(prompt, str) or prompt not in OFFSETS:
        raise ValueError('Unsupported cube instruction')
    pair, swapped = shoulders(images)
    inside = OFFSETS[prompt] == (0, 0)
    cube, cs = locate(pair, 'cube', inside)
    bowl, bs = locate(pair, 'bowl', inside)
    goal = bowl + OFFSETS[prompt]
    info = dict(cube=cube.tolist(), bowl=bowl.tolist(), goal=goal.tolist(),
                scores=[cs,bs], swapped=swapped)
    return info, trajectory(cube, goal, inside)


def trajectory(cube, goal, inside=False):
    last = np.array([.3597,0,.47177])
    # The light table sits lower. Open above the rim with the jaws clear.
    grasp = .174 if inside else .221
    release = .249 if inside else .225
    for phase, xy, z, grip, ticks in [
        ('align',cube,.38,0,20), ('descend',cube,grasp,0,22),
        ('close',cube,grasp,1,10), ('lift',cube,.397,1,23),
        ('transfer',goal,.397,1,37), ('lower',goal,release,1,25),
        ('release',goal,release,0,10), ('retreat',goal,.38,0,18),
        ('settle',goal,.38,0,285)]:
        end = np.r_[xy,z]
        for t in np.arange(1,ticks+1)/ticks:
            yield phase, last + (end-last)*t*t*(3-2*t), grip
        last = end
