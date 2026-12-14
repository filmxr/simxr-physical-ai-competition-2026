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
FEATURES = {
    'red': (.090, (835,373,-3,13,64,61), (558,447,2,12,70,72)),
    'white': (.092, (816,308,3,23,56,39), (695,433,-6,16,69,70)),
    'postfar': (.347, (571,426,-4,1,69,67), (282,210,10,9,64,56)),
    'postnear': (.347, (784,317,-8,6,56,61), (376,254,-4,-1,50,59)),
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


def peak(pair, name, i):
    u,v,dx,dy,w,h = FEATURES[name][i+1]
    ref = reference(name,i)
    search = 34
    x,y = u+dx-w//2-search, v+dy-h//2-search
    region = pair[i][y:y+h+2*search, x:x+w+2*search]
    corr = cv2.matchTemplate(region, ref, cv2.TM_CCOEFF_NORMED)
    _, score, _, (a,b) = cv2.minMaxLoc(corr)
    cv2.circle(corr,(a,b),19,-1,-1)
    patch = region[b:b+h,a:a+w]
    if (score < .59 or score - float(corr.max()) < .04
            or cv2.absdiff(patch,ref).mean() > 26):
        raise ValueError(f'Unclear {name} view {i}')
    return [u+a-search,v+b-search],round(score,4)


def fit(pixels,z):
    result = least_squares(lambda p:(project(p)-pixels).ravel(), [.4,0.,z])
    if not result.success or np.linalg.norm(result.fun)>5 or abs(result.x[2]-z)>.014:
        raise ValueError('Inconsistent stereo match')
    return result.x


PROMPT = 'Put two (2) mugs on the wire shelf'
ROUTES = frozenset((PROMPT,))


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
    post = points['postnear']
    edge = points['postfar']-post
    if (abs(edge[0])>.018 or abs(edge[1]-.292)>.022 or abs(edge[2])>.015 or
            not .15 < np.linalg.norm(points['red']-points['white']) < .27):
        raise ValueError('Unexpected shelf or mug geometry')

    # Use the visible posts to locate two separate landing sites on top.
    # Pinch the +Y wall on white, the -Y wall on red, clear of the handles.
    shelf = post+.5*edge+[.082,0.,0.]
    white,red = points['white'],points['red']
    picks = [('white',white[:2]+[0.,.042],white[2]+.100,shelf[:2]+[0.,.093],shelf[2]+.206),
             ('red',red[:2]-[0.,.039],red[2]+.101,shelf[:2]-[0.,.089],shelf[2]+.210)]
    info = dict(swapped=swapped,landmarks={k:p.tolist() for k,p in points.items()},
                scores=scores,items=[p[0] for p in picks],seconds=180,
                goals=[p[3].tolist() for p in picks])
    return info,trajectory(picks,180)


def trajectory(picks,seconds):
    last=HOME.copy()
    used=0
    for name,pick,z,goal,release in picks:
        # Draw inward during the second half of lift to keep the wrist
        # inside reach. Cross the shelf edge only after clearing the wire.
        high=release+.056
        transit=np.array([.394,-.037])
        phases=[
            ('clear',transit,max(.470,last[2]),0,36),
            ('align',pick,.387,0,38),
            ('descend',pick,z,0,31),
            ('seat',pick,z,0,5),
            ('close',pick,z,1,12),
            ('lift',pick,.374,1,28),
            ('rise',transit,high,1,41),
            ('transfer',goal,high,1,49),
            ('lower',goal,release,1,16),
            ('release',goal,release,0,9),
            ('retreat',goal,high+.022,0,19),
        ]
        for stage,xy,height,grip,n in phases:
            end=np.r_[xy,height]
            for t in np.arange(1,n+1)/n:
                yield name+'_'+stage,last+(end-last)*t*t*(3-2*t),ROTATION,grip
            used+=n
            last=end
    for _ in range(seconds*15-used):
        yield 'settle',last.copy(),ROTATION,0
