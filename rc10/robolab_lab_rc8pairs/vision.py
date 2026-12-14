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
    wall = im[8:66,400:545] if i else im[20:165,40:217]
    if (scores[i]<.61 or scores[i]-scores[1-i]<.065 or
            np.median(wall)<117 or np.ptp(wall.mean((0,1)))>32 or
            g[240:315,165:225].mean()<105 or wall.std()>38):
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


def span(pts):
    lo,hi=pts.min(0),pts.max(0)
    return (lo+hi)*.5,hi-lo+1


def check_bounds(xy,lo,hi):
    if not (np.all(xy>lo) and np.all(xy<hi)):
        raise ValueError('Outside calibrated pick or release region')
    return xy


RAIL=np.array([.168,.9858])
CROSS=np.array([RAIL[1],-RAIL[0]])


def drawer(pair):
    edges=[]
    for i,im in enumerate(pair):
        h,s,v=hsv(im)
        rect=(219,99,312,268) if not i else (204,101,300,287)
        _,front=single(components(v<133,(800,5900),rect))
        _,(w,b)=span(front)
        # Fit the leading upper corner. In the oblique view a window
        # through the open space below the tray can merge with its side.
        top=front[:,1].min()
        left=front[front[:,1]<top+9,0].min()
        # A top drawer starts about 50 pixels higher in both projections.
        if not (41<=b<=79 and 19<=w<=66 and
                ((146<=top<=168) if not i else (165<=top<=190))):
            raise ValueError('Only the middle drawer may be open')
        if (v[125:235,365:405]<148).mean()<.63:
            raise ValueError('Missing cabinet')
        if not i and ((s[171:322,140:246]>74).sum()>22 or (v[263:325,156:245]<145).sum()>32):
            raise ValueError('Unexpected payload beside drawer')
        edges.append([left,top])
    def corners(xy):
        return np.array([project(np.r_[xy-.021*RAIL+sign*.161*CROSS,.376])[i]
                         for i,sign in enumerate([1,-1])])
    fit=least_squares(lambda xy:(corners(xy)-edges).ravel(),[.52,.1])
    if not fit.success or np.linalg.norm(fit.fun)>8:
        raise ValueError('Drawer corners inconsistent')
    xy=check_bounds(fit.x,[.479,.064],[.573,.157])
    return xy,xy-.206*RAIL,-9.6
