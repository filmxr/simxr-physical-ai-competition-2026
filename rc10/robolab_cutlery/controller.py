"""Home-view RoboLab transfers. Camera-only, two RGB images and a literal instruction."""
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

HERE = Path(__file__).parent
SPOON = "Put the metal spoon that's in the wooden bowl in the mug"
SPATULA = "Put the wooden spatula in the bowl"
BOTH = "Put the fork and spoon in the ceramicmug"
ROUTES = frozenset((SPOON, SPATULA, BOTH))

# Calibrated shoulder intrinsics and native mount orientation at home.
AXES = Rotation.from_quat([[-.195, .399, .805, -.393], [.399, -.195, -.393, .805]])
ORIGINS = np.array([[.05, .57, .66], [.05, -.57, .66]])
ROTATION = np.array([[0., -1., 0.], [-1., 0., 0.], [0., 0., -1.]])
HOME = np.array([.3597, 0., .47177])

# Each visual landmark has one annotation per visible view and an expected
# height. The last two numbers are the offset from annotation to patch center.
LANDMARKS = {
    'paddle': (.264, ((706,359,-3,-2), (414,279,-9,3))),
    'wood': (.123, ((729,368,17,-10), (528,356,11,-1))),
    'fork': (.015, ((658,584,0,0), (363,384,-5,4))),
    'steel': (.039, ((913,380,5,0), (606,563,-6,1))),
    'cup': (.086, ((805,406,3,14), (502,423,2,15))),
    'office': (.082, ((529,486,4,10), (420,304,2,15))),
    'silver': (.042, ((512,382,0,0),)),
    'rim': (.068, ((500,365,0,0),)),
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
    z, views = LANDMARKS[name]
    scores, pixels = [], []
    search = 48
    for i, (u, v, dx, dy) in enumerate(views):
        ref = reference(name, i)
        h, w = ref.shape[:2]
        x, y = u+dx-w//2-search, v+dy-h//2-search
        region = pair[i][y:y+h+2*search, x:x+w+2*search]
        corr = cv2.matchTemplate(region, ref, cv2.TM_CCOEFF_NORMED)
        _, score, _, (a, b) = cv2.minMaxLoc(corr)
        cv2.circle(corr, (a, b), 14, -1, -1)
        if score < .56 or score - float(corr.max()) < .045:
            raise ValueError(f'Unclear {name} view {i} ({score:.3f}/{corr.max():.3f})')
        scores.append(round(score, 4))
        pixels.append([u+a-search, v+b-search])
    if len(views) == 1:
        # Keyboard occludes the spoon in the right image. Project visible
        # metal and rim independently onto their calibrated height planes.
        ray = AXES[0].apply(np.r_[(np.array(pixels[0])-[639.5,359.5])/[500,-500],-1])
        return ORIGINS[0]+ray*((z-ORIGINS[0,2])/ray[2]), scores
    fit = least_squares(lambda p: (project(p)-pixels).ravel(), [.5,0,z])
    if not fit.success or np.linalg.norm(fit.fun) > 5 or abs(fit.x[2]-z) > .016:
        raise ValueError(f'Inconsistent {name} stereo match')
    return fit.x, scores


def plan(prompt, images):
    """Return visual diagnostics and 15 Hz eef_frame commands. Reject on ambiguity."""
    if not isinstance(prompt, str) or prompt not in ROUTES:
        raise ValueError('Unsupported instruction')
    rgb, swapped = shoulders(images)
    # All three tables have warm wood grain. Gray or BGR arrays can
    # produce strong luminance matches, especially on the pale blade.
    for view, x in zip(rgb, (500,408)):
        table = view[320:574,x:x+350]
        if table[:,:,0].mean()-table[:,:,2].mean() < 23:
            raise ValueError('Expected native RGB tabletop')
    pair = [cv2.cvtColor(im, cv2.COLOR_RGB2BGR) for im in rgb]
    landmarks, scores = {}, {}

    def see(name):
        p, scores[name] = match(pair, name)
        landmarks[name] = p.tolist()
        return p[:2]

    if prompt == SPOON:
        bowl, metal, cup = see('rim'), see('silver'), see('office')
        if np.linalg.norm(bowl-metal-[.030,.006]) > .014:
            raise ValueError('Spoon and rim disagree')
        pick = metal - [.063, 0]
        if not (.65 < pick[0] < .76 and .24 < pick[1] < .37):
            raise ValueError('Unreachable spoon')
        path = spoon(pick, cup)
        seconds = 60
    elif prompt == SPATULA:
        blade, bowl = see('paddle'), see('wood')
        path = spatula(blade, bowl)
        seconds = 60
    else:
        path = utensils(see('fork'), see('steel'), see('cup'))
        seconds = 90
    return dict(swapped=swapped, landmarks=landmarks, scores=scores), trajectory(path, seconds)


def spoon(pick, cup):
    # Reach from the near side of the bowl. Tilt the held handle up
    # to point the scoop into the mouth of the mug.
    wrist = pick - [.087, 0]
    goal = cup + [-.010, 0]
    return [
        ('align', wrist-[.043,0], .352, 0, -33, 0, 40),
        ('descend', wrist, .219, 0, -33, 0, 29),
        ('close', wrist, .219, 0, -33, 1, 13),
        ('lift', wrist-[.020,0], .370, 0, -33, 1, 30),
        ('transfer', goal, .388, 0, 5, 1, 37),
        ('lower', goal, .296, 0, 5, 1, 23),
        ('release', goal, .296, 0, 5, 0, 10),
        ('retreat', goal, .38, 0, 5, 0, 20),
    ]


def spatula(blade, bowl):
    # Pinch the wide exposed blade. Raise the handle clear of the holder
    # before traversing the rim and lowering the handle into the bowl.
    pick = blade + [0, .005]
    goal = bowl + [0, -.024]
    return [
        ('align', pick, .526, 0, 0, 0, 26),
        ('descend', pick, .414, 0, 0, 0, 22),
        ('close', pick, .414, 0, 0, 1, 13),
        ('lift', pick, .632, 0, 0, 1, 37),
        ('transfer', goal, .632, 0, 0, 1, 34),
        ('lower', goal, .455, 0, 0, 1, 30),
        ('release', goal, .455, 0, 0, 0, 10),
        ('retreat', goal, .59, 0, 0, 0, 21),
    ]


def utensils(fork, steel, cup):
    """Place the spoon first. Bring the fork in diagonally across the remaining opening."""
    spoon_xy = steel - [.039, 0]
    fork_xy = fork + [-.006, .006]
    # The loose handle rotates in the pinch as the tool clears its support.
    # Aim the hanging tips at opposite sides of the opening. The fork needs
    # less pitch once the tines swing down during the lift.
    spoon_goal = cup + [.109, -.014]
    fork_goal = cup + [.083, -.105]
    return [
        ('align', spoon_xy, .370, 0, 0, 0, 35),
        ('descend', spoon_xy, .213, 0, 0, 0, 24),
        ('close', spoon_xy, .213, 0, 0, 1, 13),
        ('lift', spoon_xy, .397, 0, 0, 1, 32),
        ('transfer', spoon_goal, .365, 0, 44, 1, 41),
        ('lower', spoon_goal, .244, 0, 44, 1, 25),
        ('release', spoon_goal, .244, 0, 44, 0, 10),
        ('retreat', spoon_goal, .390, 0, 44, 0, 22),
        ('align', fork_xy, .395, -43, 0, 0, 44),
        ('descend', fork_xy, .168, -43, 0, 0, 33),
        ('close', fork_xy, .168, -43, 0, 1, 13),
        ('lift', fork_xy, .412, -43, 0, 1, 36),
        # Clear the protruding spoon before lowering the hanging fork.
        # Ease to the original insertion height with no lateral travel.
        ('transfer', fork_goal, .475, -43, 42, 1, 55),
        ('descend', fork_goal, .363, -43, 42, 1, 30),
        ('lower', fork_goal, .238, -43, 42, 1, 34),
        ('release', fork_goal, .238, -43, 42, 0, 10),
        ('retreat', fork_goal, .390, -43, 42, 0, 29),
    ]


def trajectory(points, seconds):
    last = np.r_[HOME, 0., 0.]
    for phase, xy, z, yaw, pitch, grip, ticks in points:
        end = np.r_[xy, z, yaw, pitch]
        for t in np.arange(1, ticks+1)/ticks:
            cmd = last + (end-last)*t*t*(3-2*t)
            rot = Rotation.from_euler('ZY', cmd[3:], degrees=True).as_matrix() @ ROTATION
            yield phase, cmd[:3], rot, grip
        last = end
    for _ in range(seconds*15 - sum(p[-1] for p in points)):
        yield 'settle', end[:3], rot, 0
