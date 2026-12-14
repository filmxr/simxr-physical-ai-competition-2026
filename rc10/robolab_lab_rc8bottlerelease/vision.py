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


def bottle(pair):
    caps=[]
    dish_light=[]
    partial=False
    for i,im in enumerate(pair):
        h,s,v=hsv(im)
        cap=(h>=97)&(h<=136)&(s>96)&(v>45)
        red=((h<12)|(h>169))&(s>70)&(v>25)
        # The far view also sees the floor and cabling below the table.
        # Exclude that area before counting candidates, never rank distractors.
        region=(270,163,535,360) if i else (270,163,490,286)
        candidates=components(cap,(18,470),region)
        _,dish=single(components(red,(230,8800),(245,155,550,360) if i else (245,155,500,286)))
        dish_light.append(float(np.median(v[dish[:,1],dish[:,0]])))
        if i and not candidates:
            # A horizontal pale barrel can cover all but the upper-left
            # edge of the cap in the near view. Require one compact blue
            # arc with pale body behind it and a consistent view of the dish.
            arc=(h>=98)&(h<=133)&(s>46)&(v>50)
            edge,pts=single(components(arc,(8,470),region))
            x,y=np.rint(edge).astype(int)
            w,b=np.ptp(pts,axis=0)+1
            pale=(v>145)&(s<52)
            if not (4<=w<=11 and 4<=b<=11 and len(pts)<=42 and
                    s[pts[:,1],pts[:,0]].max()>=78 and
                    235<y<315 and pale[y+4:y+21,x+6:x+21].mean()>.85 and
                    abs(dish[:,0].mean()-x)<23 and 35<dish[:,1].mean()-y<74 and
                    56<np.ptp(dish[:,0])<130):
                raise ValueError('Unconfirmed cap edge')
            # A cap radius projects to about seven pixels. Its partly
            # visible diagonal rim is about five pixels above and left.
            caps.append(edge+[5.,5.])
            partial=True
            continue
        uv,blue=single(candidates)
        w,b=np.ptp(blue,axis=0)+1
        if not (6<=w<=25 and 6<=b<=28 and .4<=w/b<=2.1):
            raise ValueError('Unclear bottle cap')
        if not i:
            if not (55<np.ptp(dish[:,0])<132 and 22<dish[:,0].mean()-uv[0]<83):
                raise ValueError('Unclear plate')
            # Pale barrel occupies the span immediately to the right of the cap.
            x,y=np.rint(uv).astype(int)
            if np.mean((v[y-17:y,x+23:x+78]>145)&(s[y-17:y,x+23:x+78]<77))<.64:
                raise ValueError('No pale bottle')
        elif not (13<dish[:,1].mean()-uv[1]<83):
            raise ValueError('Plate does not match')
        caps.append(uv)
    # The same red dish is in shadow on the far side. Reject pairs with
    # incompatible shading. Require subpixel consistency when inferring
    # the centre of an occluded cap from just the visible arc.
    if not -20 < dish_light[1]-dish_light[0] < 80:
        raise ValueError('Inconsistent plate appearance')
    cap_xy=stereo(caps,.159,.012,residual=.70 if partial else 2.2)
    # Horizontal bottle, axis estimated from the two foreshortened views.
    angle=50.
    axis=np.array([np.cos(np.radians(angle)),np.sin(np.radians(angle))])
    return cap_xy-.036*axis,angle


def held_rim(pair, tip):
    """Estimate heading from the visible outer base arc and the held neck.

    The base is roughly one barrel radius above the table. Fit axial reach
    as well as heading since the pinch can slide several mm at touchdown.
    The two shoulders see opposite halves of the same circular edge.
    """
    yaw = np.deg2rad(np.arange(-10., 10.01, .1))
    u = np.column_stack((np.cos(yaw),np.sin(yaw),np.zeros_like(yaw)))
    side = np.cross([0,0,1],u)
    lengths = np.arange(.254, .275, .001)
    base = np.r_[tip[:2], TABLE+.045] - lengths[None,:,None]*u[:,None,:]
    phi = np.linspace(-.75,.95,21)
    scores = []
    for i, ((f,m),image) in enumerate(zip(CAMS,pair)):
        sign = 1-2*i
        rim = (base[:,:,None,:] - sign*.045*side[:,None,None,:]*np.cos(phi)[None,None,:,None]
               + .045*np.sin(phi)[:,None]*np.array([0,0,1]))
        v = (rim-m[:,3]) @ m[:,:3]
        uv = v[...,:2]*f/v[...,2:]+[319.5,179.5]
        x,y = np.moveaxis(uv.reshape(len(u),-1,2).astype('f'),-1,0)
        gray = cv2.cvtColor(image,cv2.COLOR_RGB2GRAY).astype('f')
        def at(d):
            return cv2.remap(gray,x+sign*d,y,cv2.INTER_LINEAR)
        # Behind the rim the dish is darker than the barrel and the
        # table is lighter. The direction of contrast changes on the arc.
        edge = np.minimum(np.abs(at(1.7)-at(-1.7)),12.)
        scores.append(edge.reshape(rim.shape[:-1]).mean(axis=2))
    match = scores[0]+scores[1] - .015*((lengths-.264)*1000)**2
    j,k = np.unravel_index(match.argmax(), match.shape)
    if (min(s[j,k] for s in scores)<1.6 or match[j,k]<11.
            or j<3 or j>len(u)-4 or match[abs(yaw-yaw[j])>.04].max()>match[j,k]-1.):
        raise ValueError('Unclear held rim')
    return np.round(np.rad2deg(yaw[j]), 3),lengths[k]
