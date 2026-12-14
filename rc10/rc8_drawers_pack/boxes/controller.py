"""Camera-only tabletop plans. Input RGB, output absolute DROID eef_frame at 15 Hz."""
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp

HERE = Path(__file__).parent
PACK = 'Pack canned foods into the bin'
BOXES = 'Pack boxed foods into the bin'
HAMMERS = 'Take out all the hammers and put them on the table'
ROUTES = frozenset((PACK, BOXES, HAMMERS))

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
    'rim': (.165, (459,308,41,4,125,88), (565,222,-11,15,113,56)),
    'corner': (.003, (678,494,-21,-12,90,120), (444,390,-1,-18,89,80)),
    'redbox': (.213, (852,275,-8,56,83,71), (659,391,0,21,118,102)),
    'sugar': (.180, None, (766,432,1,30,87,101)),
    'bin': (.003, (678,494,-21,-12,90,120), (444,390,-1,-18,89,80)),
    'blue': (.031, (859,407,0,5,66,55), (548,501,0,5,69,62)),
    'soup': (.100, (771,394,-2,9,52,49), (508,394,2,9,52,49)),
    'meat': (.079, (698,345,0,10,56,53), (598,352,0,10,54,53)),
    'pudding': (.023, (767,430,-1,3,62,40), (509,429,0,2,62,40)),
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


@lru_cache(maxsize=2 * (len(FEATURES)+2))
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


TOOLS = {'red': 18, 'handle': 19, 'rim': 21}


def peak(pair, name, i):
    u,v,dx,dy,w,h = FEATURES[name][i+1]
    ref = reference(name,i)
    search = 45 if name in ('corner','redbox','sugar') else 48
    if name in TOOLS:
        search = 42
    x,y = u+dx-w//2-search, v+dy-h//2-search
    region = pair[i][y:y+h+2*search, x:x+w+2*search]
    corr = cv2.matchTemplate(region, ref, cv2.TM_CCOEFF_NORMED)
    _, score, _, (a,b) = cv2.minMaxLoc(corr)
    radius = TOOLS.get(name, 24 if name in ('bin','corner') else 13)
    cv2.circle(corr, (a,b), radius, -1, -1)
    if score < .56 or score - float(corr.max()) < .04:
        raise ValueError(f'Unclear {name} view {i} ({score:.3f}/{corr.max():.3f})')
    if name == 'bin':
        cx,cy = u+a-search,v+b-search
        if pair[i][cy-16:cy+16,cx-16:cx+16].std((0,1)).max() < 1:
            raise ValueError(f'Obscured {name} in view {i}')
    patch = region[b:b+h,a:a+w]
    bias = np.abs(patch.mean((0,1)) - ref.mean((0,1)))
    if name in TOOLS:
        detail = patch[h//2-10:h//2+10, w//2-10:w//2+10]
        if (score < .66 or score - float(corr.max()) < .045
                or detail.std((0, 1)).max() < 1 or max(bias) > 23
                or cv2.absdiff(patch, ref).mean() > 25):
            raise ValueError(f'Unexpected tool appearance {name}')
    elif max(bias) > 32 or cv2.absdiff(patch, ref).mean() > 33:
        raise ValueError(f'Unexpected {name} color in view {i}')
    return [u+a-search, v+b-search], round(score,4)


def sugar_top(pair):
    # The cracker package masks most of the far lid on the left. Intersect
    # the right ray with the lid plane and check for white box material on
    # the left at that projection.
    (x, y), score = peak(pair, 'sugar', 1)
    ray = AXES[1].apply([(x-639.5)/500, (359.5-y)/500, -1.])
    point = ORIGINS[1] + ray*(FEATURES['sugar'][0]-ORIGINS[1,2])/ray[2]
    cx, cy = np.rint(project(point)[0]).astype(int)
    patch = pair[0][cy-15:cy+15, cx-18:cx+18]
    white = cv2.inRange(cv2.cvtColor(patch, cv2.COLOR_BGR2HSV), (0,0,164), (179,48,255))
    if np.count_nonzero(white) < 40:
        raise ValueError('Missing sugar box in second view')
    return point, [score]


def match(pair, name):
    if name == 'sugar':
        return sugar_top(pair)
    pixels, scores = zip(*(peak(pair, name, i) for i in range(2)))
    z = FEATURES[name][0]
    fit = least_squares(lambda p: (project(p) - pixels).ravel(), [.5,0,z])
    if name == 'soup' and fit.x[2] > .118:
        z = .138
    residual, height = (5, .016) if name in TOOLS else (6, .015)
    if not fit.success or np.linalg.norm(fit.fun) > residual or abs(fit.x[2]-z) > height:
        raise ValueError(f'Inconsistent {name} stereo match')
    return fit.x, list(scores)


def clear_table(pair, *, check_adjacent=True):
    # Require positive evidence of visible wood in BOTH shoulders.
    # A missing detection alone cannot disambiguate these instructions.
    for i, (u,v,*_) in enumerate(FEATURES['meat'][1:]):
        patch = pair[i][v-12:v+35,u-26:u+26]
        blue,green,red = patch.mean(axis=(0,1))
        if red < 130 or red-green < 14 or green-blue < 16 or patch.std((0,1)).max() > 25:
            raise ValueError('No clear view of table beside soup')
        # A box edge can correlate weakly with the can outside this
        # window. Only the canned-food route needs the wider veto.
        if not check_adjacent:
            continue
        try:
            peak(pair,'meat',i)
        except ValueError:
            continue
        raise ValueError('Unexpected meat can beside low soup')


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

    def see(name):
        p, scores[name] = match(pair,name)
        landmarks[name] = p.tolist()
        return p[:2]

    if prompt == HAMMERS:
        red, blue, rim = see('red'), see('handle'), see('rim')
        distance = red - blue
        gap = rim - red
        if not (.006 < distance[0] < .05 and .085 < distance[1] < .126
                and .403 < gap[0] < .466 and .065 < gap[1] < .12
                and .40 < red[0] < .52 and .19 < red[1] < .30):
            raise ValueError('Unrecognized handle arrangement')
        return dict(swapped=swapped, landmarks=landmarks, scores=scores,
                    seconds=240), hammers(red, blue)

    if prompt == BOXES:
        # The raised can scene also has boxed food, but different clutter.
        clear_table(pair, check_adjacent=False)
        if not .089 <= match(pair, 'soup')[0][2] <= .110:
            raise ValueError('Expected a clear low can beside the boxes')
        corner, cracker, sugar = see('corner'), see('redbox'), see('sugar')
        if not .080 < cracker[1] - sugar[1] < .210:
            raise ValueError('Unclear box spacing')
        goal = corner + [.081,.099]
        # With more crosswise travel the box twists out early. Pinch up
        # to 12 mm deeper to keep the upper edge between the fingers.
        depth = np.clip((abs(sugar[0]-goal[0]) - .045) * .4, 0., .012)
        picks = [
            ('redbox', cracker, .307, 0, corner + [.176,.194], .411),
            ('sugar', sugar, .294-depth, -90, goal, .469),
        ]
        seconds = 180
        path = box_path
    elif prompt == PACK:
        path = can_path
        # Bin landmark is its lower near corner. Look for independent
        # agreement between soup height, support and third-can evidence.
        goal = see('bin') + [.248,.150]
        soup, blue = see('soup'), see('blue')
        height = landmarks['soup'][2]
        if .089 <= height <= .110:
            clear_table(pair)
            picks = [('soup',soup,.206,0,goal+[.020,-.043],.362)]
            seconds = 180
        elif .127 <= height <= .149:
            pudding, meat = see('pudding'), see('meat')
            if np.linalg.norm(soup-pudding) > .036:
                raise ValueError('Inconsistent raised soup and support')
            picks = [
                ('soup',soup,.243,0,goal+[.020,-.043],.362),
                ('meat',meat,.190,0,goal+[-.054,.070],.360),
            ]
            seconds = 240
        else:
            raise ValueError('Ambiguous soup height')
        picks.append(('blue',blue,.157,0,goal+[-.162,.017],.248))

    info = dict(swapped=swapped, landmarks=landmarks, scores=scores, seconds=seconds,
                items=[p[0] for p in picks], goals=[p[4].tolist() for p in picks])
    return info, path(picks,seconds)


def can_path(picks, seconds):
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
        if name == 'blue':
            # The wide lid can remain wedged between fully open pads.
            # Slide it along the pads against the inside of the near wall
            # while the can is below the rim, then lift away open.
            wall = goal - [.099,0.]
            phases[-1:] = [
                ('slide',wall,.248,0,14),
                ('free',wall,.265,0,5),
                ('retreat',wall,.410,0,19),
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


def box_path(picks, seconds):
    """Vertical pinches with a short pause at depth to let the arm catch up."""
    last = np.r_[HOME, 0.]
    used = 0
    for name, pick, z, yaw, goal, release in picks:
        high = .546 if name == 'redbox' else .462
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
            # A deeper grasp survives to the far end of the arc, where
            # inertial overshoot can send the box onto the cracker box.
            # Let go while crossing into the opening and keep the hand up.
            early = z < .288
            phases = phases[:3] + [
                ('close', pick, z, 1, 6),
                ('transfer', goal, .553, 1, len(carry)),
            ]
            if early:
                phases.extend([('release', goal, .553, 0, 12),
                               ('retreat', goal - [0.,.1], .546, 0, 17)])
            else:
                phases.extend([('lower', goal, release, 1, 12),
                               ('release', goal, release, 0, 9),
                               ('retreat', goal, .501, 0, 17)])
        for phase, xy, height, grip, ticks in phases:
            end = np.r_[xy, height, yaw]
            for index,t in enumerate(np.arange(1, ticks+1)/ticks):
                cmd = last + (end-last)*t*t*(3-2*t)
                if name == 'sugar' and phase == 'transfer':
                    cmd[:3] = carry[index]
                    if early and goal[1] - cmd[1] < .025:
                        grip = 0
                if name == 'redbox' and phase == 'transfer':
                    # Cross the rim at full height, then arc down within
                    # the reach of the extended arm.
                    cmd[2] -= .051 * max(0., (t-.67)/.33)**2
                rotation = Rotation.from_euler('z', cmd[3], degrees=True).as_matrix() @ ROTATION
                xyz = cmd[:3]
                yield name+'_'+phase, xyz, rotation, grip
            last = cmd if name == 'redbox' and phase == 'transfer' else end
            used += ticks
    for _ in range(seconds*15-used):
        yield 'settle', last[:3].copy(), rotation.copy(), 0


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


def hammers(red, blue):
    """Clear the bundled heads, leaving room on the table for each draw."""
    center = (red + blue) / 2
    moves = []
    for index, (lateral, aperture) in enumerate(((.049, 0.), (.043, .48), (.070, .32))):
        def point(dx, height, pitch, grip=aperture, side=lateral):
            hand = Rotation.from_euler('y', pitch, degrees=True).as_matrix() @ ROTATION
            tip = np.r_[center + [dx, side], height]
            return tip - .149*hand[:, 2], hand, grip

        moves.extend([
            ('align', *point(.240, .246, -22), 43),
            ('reach', *point(.374, .203, -40), 30),
            ('descend', *point(.374, .034, -39), 35),
            ('sweep', *point(.267, .036, -15), 21),
            ('scoop', *point(.187, .053 if index == 0 else .069, 0), 16),
            ('draw', *point(.102, .076 if index == 0 else .094, 11), 16),
            ('clear', *point(-.012, .080 if index == 0 else .092, 9), 18),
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
    return strokes(moves, 240)
