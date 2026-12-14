"""One-shot packing from two shoulder views. No simulator dependency."""
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

HERE = Path(__file__).parent
BOXES = 'Pack boxed foods into the bin'
BOTTLES = 'Put all the small plastic bottles in the square pail'
CARTONS = 'Put the recyclable cartons in the grey bin'
# Only include prompts with two independently verified native verdicts.
ROUTES = frozenset((BOTTLES, CARTONS))

# RoboLab calibration. All translations are in metres, in the DROID base frame.
AXES = Rotation.from_quat([[-.195, .399, .805, -.393], [.399, -.195, -.393, .805]])
ORIGINS = np.array([[.05, .57, .66], [.05, -.57, .66]])
ROTATION = np.array([[0., -1., 0.], [-1., 0., 0.], [0., 0., -1.]])
HOME = np.array([.3597, 0., .47177])

# Shoulder RGB landmarks, visual height in metres, and patch dimensions.
# Each patch is centered on an annotated feature unless shifted below.
LANDMARKS = {
    'crate': ((669,299), (611,300), .158, (259,155), (248,158)),
    'milk': ((648,474), (365,305), .180, (76,105), (76,100)),
    'juice': ((871,365), (591,484), .083, (81,69), (135,96)),
    'pail': ((860,300), (575,389), .220, (172,98), (211,175)),
    'rear': ((735,382), (542,381), .076, (35,46), None),
    'middle': ((741,450), (428,377), .105, (54,75), (53,67)),
    'front': ((835,444), (443,443), .087, (46,65), (45,62)),
    'redbox': ((852,275), (659,391), .213, (83,71), (118,102)),
    'sugar': ((865,261), (766,432), .180, None, (87,101)),
    'bin': ((678,494), (444,390), .003, (90,120), (89,80)),
}
PATCH_SHIFT = {
    'crate': ((3,21), (3,17)),
    'milk': ((-1,39), (16,42)),
    'juice': ((0,3), (0,15)),
    'pail': ((-3,57), (0,25)),
    'rear': ((-2,15), (0,0)),
    'middle': ((-4,24), (6,23)),
    'front': ((-5,20), (7,21)),
    'redbox': ((-8,56),(0,21)),
    'sugar': ((0,0),(1,30)),
    'bin': ((-21,-12),(-1,-18)),
}
# Only one shoulder sees each of these objects in full. Project a ray
# through the visible cap or lid and check the other view for consistency.
PARTIAL = {'sugar': 1, 'rear': 0}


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


@lru_cache(maxsize=2 * (len(LANDMARKS)+2))
def reference(name, index):
    image = cv2.imread(str(HERE / f'{name}{index}.png'))
    if image is None:
        raise ValueError(f'Missing visual reference for {name}')
    return image


def backdrop(bgr):
    # Coarse appearance of the fixed room above the table and home arm.
    return cv2.resize(bgr[20:182,130:1150], (64,12), interpolation=cv2.INTER_AREA)


def wrist_at_home(bgr, i):
    """Fixed wrist housing in each shoulder image, above the work surface."""
    x = (820, 395)[i]
    return cv2.resize(bgr[166:234, x:x+74], (32,30), interpolation=cv2.INTER_AREA)


def match(pair, name):
    """Find an isolated peak in each view, then check stereo reprojection."""
    pixels, scores = [], []
    search = 33 if name in ('rear', 'front', 'middle') else 45
    for i, (u, v) in enumerate(LANDMARKS[name][:2]):
        if PARTIAL.get(name, i) != i:
            continue
        ref = reference(name, i)
        h, w = ref.shape[:2]
        dx, dy = PATCH_SHIFT.get(name, ((0,0), (0,0)))[i]
        x, y = u + dx - w//2 - search, v + dy - h//2 - search
        region = pair[i][y:y+h+2*search, x:x+w+2*search]
        corr = cv2.matchTemplate(region, ref, cv2.TM_CCOEFF_NORMED)
        _, score, _, (a, b) = cv2.minMaxLoc(corr)
        radius = 24 if name in ('bin','pail','crate') else 13
        cv2.circle(corr, (a, b), radius, -1, -1)
        if score < .56 or score - float(corr.max()) < .04:
            raise ValueError(f'Unclear {name} view {i} ({score:.3f}/{corr.max():.3f})')
        # Correlation alone can still fire on an outline around an occlusion.
        patch = region[b:b+h, a:a+w]
        bias = np.abs(patch.mean((0,1)) - ref.mean((0,1)))
        if bias.max() > 32 or cv2.absdiff(patch, ref).mean() > 33:
            raise ValueError(f'Unexpected {name} color in view {i}')
        if name in ('pail', 'crate'):
            cx,cy = u+a-search, v+b-search
            if pair[i][cy-16:cy+16,cx-16:cx+16].std((0,1)).max() < 1:
                raise ValueError('Obscured container opening')
        scores.append(round(score, 4))
        pixels.append([u+a-search, v+b-search])

    z = LANDMARKS[name][2]
    if name in PARTIAL:
        i = PARTIAL[name]
        x, y = pixels[0]
        ray = AXES[i].apply([(x-639.5)/500, (359.5-y)/500, -1.])
        point = ORIGINS[i] + ray*(z-ORIGINS[i,2])/ray[2]
        cx, cy = np.rint(project(point)[1-i]).astype(int)
        roi = pair[1-i][cy-15:cy+15, cx-18:cx+18]
        # The small bottle at the back is completely hidden by the pail
        # on the right. Check that the corresponding patch sees its wall.
        if name == 'rear':
            grey = cv2.inRange(cv2.cvtColor(roi, cv2.COLOR_BGR2HSV), (0,0,80), (179,50,210))
            if np.mean(grey) < 160 or roi.std() < 1:
                raise ValueError('Missing pail occlusion')
            return point, scores
        white = cv2.inRange(cv2.cvtColor(roi, cv2.COLOR_BGR2HSV), (0,0,164), (179,48,255))
        if np.count_nonzero(white) < 40:
            raise ValueError(f'No corresponding {name} surface')
        return point, scores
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
    for i, frame in enumerate(pair):
        if cv2.absdiff(backdrop(frame), reference('room', i)).mean() > 4.5:
            raise ValueError('Unrecognized home camera')
        wrist = wrist_at_home(frame, i)
        if wrist.std() < 12 or cv2.absdiff(wrist, reference('home', i)).mean() > 22:
            raise ValueError('Expected open home pose')
    landmarks, scores = {}, {}

    def see(name):
        p, scores[name] = match(pair, name)
        landmarks[name] = p.tolist()
        return p[:2]

    # Grasp height is commanded at the eef_frame. Positive Y is left.
    if prompt == BOXES:
        # Locate the near lower bin corner. Leave the existing condiment
        # undisturbed and put the two boxes into separate parts of the bin.
        corner = see('bin')
        picks = [
            ('redbox', see('redbox'), .307, 0, corner + [.176,.194], .411),
            ('sugar', see('sugar'), .294, -90, corner + [.081,.099], .469),
        ]
        seconds = 180

    elif prompt == BOTTLES:
        goal = see('pail')
        rear, front, middle = (see(n) for n in ('rear', 'front', 'middle'))
        # Close along X for the two bottles beside the rim, then cross
        # the remaining bottle at an angle to clear the neighbouring jug.
        if min(rear[1],front[1]) - goal[1] < .157 or rear[0] - front[0] < .133:
            raise ValueError('Tight or uncertain bottle spacing')
        picks = [
            ('rear', rear, .177, -90, goal + [.042,-.030], .408),
            ('front', front, .191, -90, goal + [-.044,-.030], .408),
            ('middle', middle, .194, -45, goal + [0.,.042], .416),
        ]
        seconds = 180

    elif prompt == CARTONS:
        goal = see('crate')
        # Pinch the upright carton across its gable ends. The orange
        # carton lies on its side, with the printed panel facing up.
        picks = [
            ('milk', see('milk'), .278, 41, goal + [-.054,.101], .377),
            ('juice', see('juice') + [.010,-.004], .189, -32, goal + [-.014,-.085], .334),
        ]
        seconds = 90

    info = dict(swapped=swapped, landmarks=landmarks, scores=scores,
                items=[p[0] for p in picks], goals=[p[4].tolist() for p in picks])
    return info, trajectory(picks, seconds)


def high_carry(start, end):
    """Lift first, then use the remaining per-tick travel for translation."""
    for ticks in range(39, 49):
        i = np.arange(1, ticks+1)
        t = np.minimum(i/22., 1.)
        heights = start[2] + (end[2]-start[2])*t*t*(3-2*t)
        dz = np.diff(np.r_[start[2], heights])
        speed = np.sqrt(.0248**2-dz**2)
        speed *= np.clip((i-3)/5, 0, 1) * np.minimum((ticks+1-i)/4, 1)
        if speed.sum() >= np.linalg.norm(end[:2]-start[:2]):
            progress = np.cumsum(speed)/speed.sum()
            return np.column_stack((start[:2] + np.outer(progress, end[:2]-start[:2]), heights))
    raise ValueError('Transfer too long')


def trajectory(picks, seconds):
    """Vertical pinches with a short pause at depth to let the arm catch up."""
    last = np.r_[HOME, 0.]
    used = 0
    for name, pick, z, yaw, goal, release in picks:
        high = .546 if name == 'redbox' else .462
        if name == 'milk':
            high = .493
        align = max(34, int(np.linalg.norm(last[:2] - pick)*105))
        transfer = max(42, int(np.linalg.norm(pick - goal)*117))
        phases = [
            ('align', pick, high, 0, align),
            ('descend', pick, z, 0, 27),
            ('seat', pick, z, 0, 6),
            ('close', pick, z, 1, 11),
            ('lift', pick, high, 1, 31),
            ('transfer', goal, high, 1, transfer),
            ('lower', goal, release, 1, 22),
            ('release', goal, release, 0, 9),
            ('retreat', goal, .494 if name == 'redbox' else high, 0, 17),
        ]
        if name == 'sugar':
            # Keep the heavy box moving until it clears the near lip.
            carry = high_carry(np.r_[pick, z], np.r_[goal, .553])
            phases = phases[:3] + [
                ('close', pick, z, 1, 6),
                ('transfer', goal, .553, 1, len(carry)),
                ('lower', goal, release, 1, 12),
                ('release', goal, release, 0, 9),
                ('retreat', goal, .501, 0, 17),
            ]
        for phase, xy, height, grip, ticks in phases:
            end = np.r_[xy, height, yaw]
            for index,t in enumerate(np.arange(1, ticks+1)/ticks):
                cmd = last + (end-last)*t*t*(3-2*t)
                if name == 'sugar' and phase == 'transfer':
                    cmd[:3] = carry[index]
                if name == 'redbox' and phase == 'transfer':
                    # Cross the rim at full height, then arc down within
                    # the reach of the extended arm.
                    cmd[2] -= .051 * max(0., (t-.67)/.33)**2
                rotation = Rotation.from_euler('z', cmd[3], degrees=True).as_matrix() @ ROTATION
                xyz = cmd[:3]
                if name == 'front':
                    # Tilt about the pinch centre on the low approach.
                    # This leaves room for the wrist at short reach.
                    tilt = np.clip((.38-cmd[2])/.15, 0., 1.) * 6
                    rotation = Rotation.from_euler('y', tilt, degrees=True).as_matrix() @ rotation
                    xyz = xyz - [0., 0., .136] - .136 * rotation[:,2]
                yield name+'_'+phase, xyz, rotation, grip
            last = cmd if name == 'redbox' and phase == 'transfer' else end
            used += ticks
    for _ in range(seconds*15-used):
        yield 'settle', last[:3].copy(), rotation.copy(), 0
