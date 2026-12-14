"""Camera-only tabletop plans. Input RGB, output absolute DROID eef_frame at 15 Hz."""
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

HERE = Path(__file__).parent
# Calibration, arm convention and normalized matching adapted from robolab_sort.
AXES = Rotation.from_quat([[-.195, .399, .805, -.393], [.399, -.195, -.393, .805]])
ORIGINS = np.array([[.05, .57, .66], [.05, -.57, .66]])
ROTATION = np.array([[0., -1., 0.], [-1., 0., 0.], [0., 0., -1.]])
HOME = np.array([.3597, 0., .47177])

# Each feature has an expected height and left and right annotations
# (u, v, dx, dy, width, height). Offsets select less occluded texture.
FEATURES = {}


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
            and cv2.absdiff(table[:,:,0],table[:,:,2]).mean() > 8
            and cv2.matchTemplate(mount(frame,i),reference('mount',i),
                                  cv2.TM_CCOEFF_NORMED)[0,0] > .89)


PROMPT = 'Put three (3) fruits on the plate'
ROUTES = frozenset((PROMPT,))
FEATURES = {
    'plate': (.026, (878,367,0,0,173,104), (636,534,0,-8,212,190)),
    'orange': (.046, (887,356,0,0,48,44), (653,532,0,0,56,60)),
}


def peak(pair, name, i):
    u,v,dx,dy,w,h = FEATURES[name][i+1]
    ref = reference(name,i)
    search = 36
    x,y = u+dx-w//2-search, v+dy-h//2-search
    region = pair[i][y:y+h+2*search, x:x+w+2*search]
    corr = cv2.matchTemplate(region, ref, cv2.TM_CCOEFF_NORMED)
    _, score, _, (a,b) = cv2.minMaxLoc(corr)
    cv2.circle(corr,(a,b),19,-1,-1)
    patch = region[b:b+h,a:a+w]
    if (score < .68 or score - float(corr.max()) < .04
            or cv2.absdiff(patch,ref).mean() > 26):
        raise ValueError(f'Unclear {name} view {i}')
    return [u+a-search,v+b-search],round(score,4)


def fit(pixels,z):
    result = least_squares(lambda p:(project(p)-pixels).ravel(), [.4,-.17,z])
    if not result.success or np.linalg.norm(result.fun)>5 or abs(result.x[2]-z)>.011:
        raise ValueError('Inconsistent stereo match')
    return result.x


def yellow(im,i):
    # Reject merged masks, isolated highlights, the distant orange and squash.
    mask = cv2.inRange(cv2.cvtColor(im,cv2.COLOR_BGR2HSV),(23,128,100),(43,255,255))
    _,_,stats,centers = cv2.connectedComponentsWithStats(mask)
    bounds = ((774,893,382,472),(451,582,426,541))[i]
    x0,x1,y0,y1 = bounds
    fruit = []
    for (x,y,w,h,area),center in zip(stats,centers):
        u,v = center
        if not (x0<u<x1 and y0<v<y1 and area>180):
            continue
        if not (355<area<1680 and 19<=w<=52 and 18<=h<=54):
            raise ValueError('Unexpected fruit shape')
        fruit.append((center,int(area)))
    if len(fruit)!=2:
        raise ValueError('Expected two separate lemons')
    # The lemon closest to the arm is lower in both views.
    return sorted(fruit,key=lambda f:-f[0][1])


def plan(prompt, images):
    if not isinstance(prompt,str) or prompt not in ROUTES:
        raise ValueError('Unsupported instruction')
    rgb, swapped = shoulders(images)
    pair = [cv2.cvtColor(im,cv2.COLOR_RGB2BGR) for im in rgb]
    if not all(home_view(frame,i) for i,frame in enumerate(pair)):
        raise ValueError('Unrecognized home camera')
    points,scores = {},{}
    for name,(z,*_) in FEATURES.items():
        pixels,conf = zip(*(peak(pair,name,i) for i in range(2)))
        points[name] = fit(pixels,z)
        scores[name] = list(conf)
    fruit = [yellow(im,i) for i,im in enumerate(pair)]
    for j,key in enumerate(('near','far')):
        pixels,areas = zip(*(view[j] for view in fruit))
        points[key] = fit(pixels,.024)
        scores[key] = list(areas)
    goal = points['plate'][:2]
    orange = points['orange'][:2]-goal
    near,far = (points[k][:2] for k in ('near','far'))
    if (np.linalg.norm(orange)>.056 or not -.051<orange[1]<.004 or
            not .067<far[0]-near[0]<.117 or abs(far[1]-near[1])>.032 or
            not .145<near[1]-goal[1]<.256):
        raise ValueError('Unclear plate or fruit arrangement')
    # Leave the orange in place. Pinch across each lemon's short axis
    # and release them over separate unoccupied patches of the plate.
    picks = [('near',near,.160,-7,goal+[-.039,.044],.214),
             ('far',far,.161,25,goal+[.069,.037],.216)]
    info = dict(swapped=swapped,landmarks={k:p.tolist() for k,p in points.items()},
                scores=scores,items=[p[0] for p in picks],seconds=200,
                goals=[p[4].tolist() for p in picks])
    return info,trajectory(picks,200)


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
