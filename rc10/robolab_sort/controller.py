"""One-shot bin sorting from two shoulder views. No simulator dependency."""
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

HERE = Path(__file__).parent
SNACKS = 'Put away the snacks in the bin'
WHITE = 'Put all white objects and yellow objects in the grey bin'
RED = 'Put all the red things in the grey bin'
ELECTRONICS = 'Put the electronic devices in the grey bin'
BLOCKS = 'Put all the cubes and blocks in the bin'
ROUTES = frozenset((SNACKS, WHITE, RED, ELECTRONICS, BLOCKS))

# RoboLab calibration. All translations are in metres, in the DROID base frame.
AXES = Rotation.from_quat([[-.195, .399, .805, -.393], [.399, -.195, -.393, .805]])
ORIGINS = np.array([[.05, .57, .66], [.05, -.57, .66]])
ROTATION = np.array([[0., -1., 0.], [-1., 0., 0.], [0., 0., -1.]])
HOME = np.array([.3597, 0., .47177])

# Shoulder RGB landmarks, visual height in metres, and patch dimensions.
# Each patch is centered on an annotated feature unless shifted below.
LANDMARKS = {
    'toybin': ((816,334), (613,419), .114, (161,91), (163,139)),
    'far': ((727,397), (531,386), .057, (42,38), (31,23)),
    'near': ((692,465), (443,373), .059, (48,56), (46,44)),
    'tilted': ((783,438), (476,422), .058, (41,46), (34,23)),
    'red': ((635,455), (476,356), .024, (48,48), (41,40)),
    'blue': ((736,445), (487,408), .026, (42,44), (31,23)),
    'yellow': ((613,597), (353,365), .026, (59,66), (39,34)),
    'green': ((565,563), (383,343), .026, (53,57), (26,24)),
    'phone': ((804,474), (441,446), .039, (80,68), (82,39)),
    'remote': ((877,436), (508,523), .017, (81,59), (97,69)),
    'mouse': ((898,381), (626,564), .012, (52,40), (80,72)),
    'deskbin': ((782,310), (661,392), .112, (156,61), (160,127)),
    # The keyboard settles into the opening during the four warmup ticks.
    'keys': ((745,319), (617,359), .120, (143,38), (111,105)),
    'scarlet': ((668,366), (558,339), .080, (55,64), (58,56)),
    'bowl': ((859,376), (585,487), .060, (104,78), (120,103)),
    'tub': ((595,452), (429,310), .115, (206,190), (126,92)),
    'porcelain': ((643,471), (392,321), .140, (84,88), (78,64)),
    'banana': ((770,506), (396,416), .058, (112,102), (98,64)),
    'tray': ((841,300), (651,414), .162, (159,88), (205,160)),
    'apple': ((796,342), (668,445), .030, (34,32), (40,40)),
    'yogurt': ((840,358), (625,475), .053, (36,34), (44,44)),
    'pail': ((620,510), (329,295), .194, (169,146), (115,79)),
}
PATCH_SHIFT = {
    'toybin': ((10,36), (9,18)),
    'far': ((0,6), (-2,1)),
    'near': ((0,10), (2,9)),
    'tilted': ((-1,10), (1,0)),
    'blue': ((1,0), (0,-5)),
    'green': ((0,0), (-6,-3)),
    'yellow': ((0,0), (-4,0)),
    'remote': ((3,2), (0,0)),
    'deskbin': ((18,39), (16,26)),
    'scarlet': ((0,14), (-2,14)),
    'bowl': ((0,8), (0,7)),
    'tub': ((-17,16), (-41,20)),
    'porcelain': ((2,14), (3,15)),
    'banana': ((-12,-6), (7,-6)),
    'tray': ((19,52), (-15,22)),
    'yogurt': ((0,6), (0,10)),
    'pail': ((0,2), (4,19)),
}


# The far camera sees only a fragment of these toys behind the bin rim
# or figurine. Use the complete foreground silhouette in the near view
# and require corresponding color at the reprojected position.
PARTIAL = {
    'green': ((47,145,12), (78,255,86)),
    'yellow': ((22,145,70), (36,255,245)),
    'blue': ((105,135,12), (133,255,109)),
    'far': ((6,90,90), (19,255,255)),
    'tilted': ((6,90,90), (19,255,255)),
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


@lru_cache(maxsize=2 * (len(LANDMARKS)+1))
def reference(name, index):
    image = cv2.imread(str(HERE / f'{name}{index}.png'))
    if image is None:
        raise ValueError(f'Missing visual reference for {name}')
    return image


def backdrop(bgr):
    # Coarse appearance of the fixed room above the table and home arm.
    return cv2.resize(bgr[20:182,130:1150], (64,12), interpolation=cv2.INTER_AREA)


def match(pair, name):
    """Find an isolated peak in each view, then check stereo reprojection."""
    pixels, scores = [], []
    search = 35 if name in PARTIAL else 48
    for i, (u, v) in enumerate(LANDMARKS[name][:2]):
        if i and name in PARTIAL:
            x,y = pixels[0]
            ray = AXES[0].apply([(x-639.5)/500, (359.5-y)/500, -1.])
            point = ORIGINS[0] + ray*(LANDMARKS[name][2]-ORIGINS[0,2])/ray[2]
            cx,cy = np.rint(project(point)[1]).astype(int)
            roi = pair[1][cy-12:cy+12, cx-12:cx+12]
            valid = cv2.inRange(cv2.cvtColor(roi, cv2.COLOR_BGR2HSV), *PARTIAL[name])
            coverage = np.count_nonzero(valid)/valid.size
            if coverage < .145:
                raise ValueError(f'No matching {name} color in second view')
            return point, scores + [round(coverage, 4)]
        ref = reference(name, i)
        h, w = ref.shape[:2]
        dx, dy = PATCH_SHIFT.get(name, ((0,0), (0,0)))[i]
        x, y = u + dx - w//2 - search, v + dy - h//2 - search
        region = pair[i][y:y+h+2*search, x:x+w+2*search]
        corr = cv2.matchTemplate(region, ref, cv2.TM_CCOEFF_NORMED)
        _, score, _, (a, b) = cv2.minMaxLoc(corr)
        radius = 24 if name in ('pail', 'tray', 'tub', 'deskbin', 'keys', 'toybin') else 13
        cv2.circle(corr, (a, b), radius, -1, -1)
        if score < .56 or score - float(corr.max()) < .04:
            raise ValueError(f'Unclear {name} view {i} ({score:.3f}/{corr.max():.3f})')
        # Correlation alone can still fire on an outline around an occlusion.
        patch = region[b:b+h, a:a+w]
        bias = np.abs(patch.mean((0,1)) - ref.mean((0,1)))
        if bias.max() > 32 or cv2.absdiff(patch, ref).mean() > 33:
            raise ValueError(f'Unexpected {name} color in view {i}')
        # A visible outline can still match when the opening is obscured.
        if name in ('tray', 'tub', 'deskbin', 'toybin'):
            cx, cy = u+a-search, v+b-search
            center = pair[i][cy-16:cy+16, cx-16:cx+16]
            if center.std((0,1)).max() < 1:
                raise ValueError(f'Obscured {name} landmark in view {i}')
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
        raise ValueError('Unsupported sorting instruction')
    rgb, swapped = shoulders(images)
    pair = [cv2.cvtColor(im, cv2.COLOR_RGB2BGR) for im in rgb]
    for i, frame in enumerate(pair):
        if cv2.absdiff(backdrop(frame), reference('room', i)).mean() > 4.5:
            raise ValueError('Unrecognized home camera')
    landmarks, scores = {}, {}

    def see(name):
        p, scores[name] = match(pair, name)
        landmarks[name] = p.tolist()
        return p[:2]

    # Grasp height is commanded at the eef_frame. Positive Y is left.
    if prompt == SNACKS:
        goal = see('pail')
        picks = [
            ('apple', see('apple'), .159, -90, goal + [.018, .009], .380),
            ('yogurt', see('yogurt'), .162, -90, goal + [-.015, -.008], .380),
        ]
        seconds = 120
    elif prompt == WHITE:
        goal = see('tray')
        # Pinch the exposed mug wall away from its handle, then cross the
        # narrow part of the curved fruit with the fingers along X.
        picks = [
            ('porcelain', see('porcelain') + [0., .043], .238, 0, goal + [.080, .044], .357),
            ('banana', see('banana') - [.009, 0.], .206, 90, goal + [-.068, 0.], .324),
        ]
        seconds = 60
    elif prompt == RED:
        goal = see('tub')
        # Both red vessels exceed the span for an external grasp. Pinch
        # their near walls and place the bowl first, leaving room aft.
        picks = [
            ('bowl', see('bowl') + [0., .068], .171, 0, goal + [-.065, .053], .306),
            ('scarlet', see('scarlet') + [0., .038], .183, 0, goal + [.084, .031], .307),
        ]
        seconds = 60

    elif prompt == ELECTRONICS:
        goal = see('deskbin')
        # Only accept a keyboard already resting across the bin. Work from
        # the far end of the opening toward the closest free corner.
        keys = see('keys')
        if np.linalg.norm(keys-goal) > .14:
            raise ValueError('Keyboard outside expected bin area')
        picks = [
            ('phone', see('phone'), .170, -90, goal + [.053, -.012], .328),
            ('remote', see('remote'), .152, -9, goal + [-.015, -.074], .310),
            # Angle the far finger away from the protruding bin handle.
            ('mouse', see('mouse') + [0., -.014], .159, -108, goal + [-.077, -.051], .334),
        ]
        seconds = 180

    elif prompt == BLOCKS:
        goal = see('toybin')
        # Work outwards from the bin. Align the jaws with visible cube
        # faces and grasp the last two blocks across X to clear the toy.
        layout = [
            ('far', 0, -.111, -.045),
            ('tilted', 34, -.035, -.045),
            ('blue', 0, .040, -.045),
            ('near', -63, .112, -.045),
            ('red', 0, -.080, .042),
            ('green', 90, .000, .042),
            ('yellow', 90, .080, .042),
        ]
        centers = {name: see(name) for name, *_ in layout}
        picks = []
        for name, yaw, x, y in layout:
            pick = centers[name]
            depth = .174 if name in ('far', 'tilted', 'near') else .164
            release = .279
            if name == 'near' and np.linalg.norm(pick - centers['red']) < .115:
                # With little room for the open jaw, the cube can turn in
                # the grasp. Leave room for it to clear both jaws and rim.
                x, y, release = .101, -.031, .322
            if name == 'green' and np.linalg.norm(pick - centers['yellow']) < .10:
                # Keep the trailing finger clear of the yellow block.
                pick = pick + [0., .012]
                yaw = 82
            picks.append((name, pick, depth, yaw, goal + [x,y], release))
        seconds = 240

    info = dict(swapped=swapped, landmarks=landmarks, scores=scores,
                items=[p[0] for p in picks], goals=[p[4].tolist() for p in picks])
    if prompt == ELECTRONICS and np.linalg.norm(goal - landmarks['mouse'][:2]) < .270:
        return info, _clear_mouse_rim(trajectory(picks, seconds))
    return info, trajectory(picks, seconds)


def _clear_mouse_rim(steps):
    """Keep the outer knuckle off the bin when the mouse is beside its handle."""
    for phase, xyz, rotation, grip in steps:
        if phase in ('mouse_descend', 'mouse_seat', 'mouse_close', 'mouse_lift'):
            # Approach from the free end, reversing the arc on lift. Turn
            # about the jaw axis at the grip site so the pads stay level.
            rise = np.clip((xyz[2] - .159) / .250, 0., 1.)
            weight = 1. - rise**2
            tipped = rotation @ Rotation.from_euler('x', -22 * weight, degrees=True).as_matrix()
            xyz = xyz + .136826 * (rotation[:, 2] - tipped[:, 2])
            xyz -= .030 * np.sin(np.pi * rise)**2 * rotation[:, 1]
            xyz[2] += .003 * weight  # Allow for the lower edge of the tilted pad.
            rotation = tipped
        yield phase, xyz, rotation, grip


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
        if seconds == 240:
            # Lift clear of the bin, then translate. Keep the closing dwell
            # and limit lateral peak velocity on the long runs.
            phases = [
                ('align', pick, .367, 0, max(28, round(align*.71))),
                ('descend', pick, z, 0, 21),
                ('seat', pick, z, 0, 3),
                ('close', pick, z, 1, 10),
                ('lift', pick, .366, 1, 21),
                ('transfer', goal, .366, 1, max(23, round(transfer*.74))),
                ('lower', goal, release, 1, 12),
                ('release', goal, release, 0, 7),
                ('retreat', goal, .364, 0, 11),
            ]
        elif name in ('phone', 'remote', 'mouse', 'bowl', 'scarlet'):
            # Short moves can be made with fewer samples. Retain all
            # dwell and finger actuation rows.
            phases = [(stage,xy,h,g, n if stage in ('seat','close','release')
                       else max(12, round(.79*n))) for stage,xy,h,g,n in phases]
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
