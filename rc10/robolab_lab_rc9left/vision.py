"""Visual selection and table geometry for the bright laboratory, RGB only."""
import json
from pathlib import Path
import cv2
import numpy as np
from scipy.optimize import least_squares

HERE = Path(__file__).parent
CAMS = [(f, np.array(m)) for f, m in json.loads((HERE/'calibration.json').read_text())]
HOME = [cv2.imread(str(HERE/f'hand{i}.png'), cv2.IMREAD_GRAYSCALE) for i in range(2)]
TABLE = .106


def rgb640(im):
    if isinstance(im, bytes):
        data = cv2.imdecode(np.frombuffer(im, np.uint8), cv2.IMREAD_COLOR) if im else None
        if data is None:
            raise ValueError('Undecodable shoulder')
        im = data[:, :, ::-1]
    if not isinstance(im, np.ndarray) or im.dtype != np.uint8 or im.shape not in (
            (720,1280,3), (360,640,3), (352,624,3)):
        raise ValueError('Invalid RGB shoulder')
    return cv2.resize(im,(640,360)) if im.shape[1]!=640 else im


def rgb_pair(views):
    try:
        pair = tuple(rgb640(im) for im in views)
    except TypeError as exc:
        raise ValueError('Expected paired shoulders') from exc
    if len(pair)!=2:
        raise ValueError('Expected paired shoulders')
    return pair


def camera(im):
    """Distinguish both home projections and require light wall and table."""
    g = cv2.cvtColor(im,cv2.COLOR_RGB2GRAY)
    cap = g[:122,300:405]
    scores = [cv2.minMaxLoc(cv2.matchTemplate(cap, ref, cv2.TM_CCOEFF_NORMED))[1] for ref in HOME]
    i = int(np.argmax(scores))
    wall = im[20:165,400:545] if i else im[20:165,40:245]
    if (scores[i]<.61 or scores[i]-scores[1-i]<.065 or
            np.median(wall)<117 or np.ptp(wall.mean((0,1)))>32 or
            g[240:315,205:320].mean()<105 or wall.std()>38):
        raise ValueError('Unrecognized laboratory shoulder')
    if i:
        window=im[:180,120:195].astype(np.int16)
        if (window[:,:,0]-window[:,:,2]).mean() < -6:
            raise ValueError('Inverted shoulder color channels')
    return i


def ordered(views):
    pair = rgb_pair(views)
    ids = tuple(map(camera,pair))
    if ids[0]==ids[1]:
        raise ValueError('Duplicate camera')
    return (pair[::-1] if ids[0] else pair), bool(ids[0])


def project(point):
    pixels = []
    for f,m in CAMS:
        d = (point-m[:,3]) @ m[:,:3]
        pixels.append(d[:2]*f/d[2]+[319.5,179.5])
    return np.array(pixels)


def stereo(pixels, z, tolerance, residual=7):
    fit = least_squares(lambda p:(project(p)-pixels).ravel(), [.4,-.23,z])
    if not fit.success or np.linalg.norm(fit.fun)>residual or abs(fit.x[2]-z)>tolerance:
        raise ValueError('Inconsistent stereo')
    return fit.x[:2]


def components(mask, area, region):
    x,y,x2,y2 = region
    _,labels,stats,centers = cv2.connectedComponentsWithStats(mask[y:y2,x:x2].astype(np.uint8))
    return [(centers[j]+[x,y], np.array(np.where(labels==j)).T[:,::-1]+[x,y])
            for j,(_,_,_,_,a) in enumerate(stats) if j and area[0]<=a<=area[1]]


def single(found):
    if len(found)!=1:
        raise ValueError('Ambiguous or missing target')
    return found[0]


def hsv(im):
    return cv2.split(cv2.cvtColor(im,cv2.COLOR_RGB2HSV))


def cup(pair):
    rims = []
    for i,im in enumerate(pair):
        h,s,v = hsv(im)
        mask=(h>=87)&(h<=115)&(s>67)&(v>58)
        _,pts=single(components(mask, (340,2350) if not i else (550,6000),
                                (335,169,525,317) if not i else (235,206,530,360)))
        w,b = np.ptp(pts,axis=0)+1
        if not ((39<=w<=93 and b>=15) if i else (24<=w<=51 and 22<=b<=54)):
            raise ValueError('Unexpected cup silhouette')
        # Reject a second item, a stack or an obstruction above the rim.
        region = (50,198,488,296) if not i else (267,228,610,356)
        extras = ((s>65) & (v>50) & ~mask) | (v<92)
        x,y = pts.min(0)
        if (components(extras,(32,100000),region) or
                len(components(mask,(90,100000),region)) != 1 or
                v[y-16:y,x:x+w].min() < 115 or len(pts)/(w*b) < .70):
            raise ValueError('Obstructed cup or cluttered table')
        # The near camera often clips the lower wall. Use the top ellipse.
        rims.append([np.mean([pts[:,0].min(),pts[:,0].max()]),pts[:,1].min()+(.28 if i else .115)*w])
    return stereo(rims, TABLE+.075,.021), 0.
