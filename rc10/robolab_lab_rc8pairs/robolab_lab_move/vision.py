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


def plane(pixel, z, view=0):
    f,m=CAMS[view]
    ray=m[:,:3] @ np.r_[(np.asarray(pixel)-[319.5,179.5])/f,1.]
    return (m[:,3]+ray*((z-m[2,3])/ray[2]))[:2]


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
        # The near camera often clips the lower wall. Use the top ellipse.
        rims.append([np.mean([pts[:,0].min(),pts[:,0].max()]),pts[:,1].min()+(.28 if i else .115)*w])
    return stereo(rims, TABLE+.075,.021), 0.


def marker(pair):
    # The long axis is sharply foreshortened. Average the two dark ends
    # after lifting them onto the marker centre plane.
    h,s,v=hsv(pair[0])
    dark=(v<126)&(s<115)
    parts=components(dark,(9,210),(363,199,500,304))
    if len(parts) not in (1,2):
        raise ValueError('Marker silhouette not isolated')
    pts=np.vstack([p for _,p in parts])
    w,b=np.ptp(pts,axis=0)
    if not (12<=w<=31 and 8<=b<=20 and 45<=len(pts)<=170):
        raise ValueError('Unexpected marker')
    xy0,xy1=[plane(uv,TABLE+.009) for uv in (pts.min(0),pts.max(0))]
    axis=xy0-xy1
    angle=np.rad2deg(np.arctan2(axis[1],axis[0]))
    if not (.100<np.linalg.norm(axis)<.186 and -58<angle<-27):
        raise ValueError('Unclear marker orientation')
    xy=plane((pts.min(0)+pts.max(0))*.5,TABLE+.009)
    # A strip of the pen is visible at the bottom of the second view.
    x,y=np.rint(project(np.r_[xy,TABLE+.009])[1]).astype(int)
    _,sat,val=hsv(pair[1])
    if np.count_nonzero(sat[230:,240:510]>75)>580:
        raise ValueError('Unexpected object by the marker')
    dark2=(val<128)&(sat<88)
    if y>367 or np.count_nonzero(dark2[y-14:y+15,x-48:x+49])<34:
        raise ValueError('Missing marker in the near view')
    return xy,angle


def block(pair):
    def yellow(im):
        h,s,v=hsv(im)
        return (h>=17)&(h<=39)&(s>69)&(v>43)
    uv,pts=single(components(yellow(pair[0]),(38,285),(345,190,530,320)))
    w,b=np.ptp(pts,axis=0)+1
    if not (7<=w<=18 and 7<=b<=18 and .65<=w/b<=1.5 and len(pts)>.55*w*b):
        raise ValueError('Not a compact block')
    xy=plane(uv,TABLE+.015)
    # The near camera clips the whole block on some starts. If its top
    # should clear the border, demand a consistent second observation.
    u,v=np.rint(project(np.r_[xy,TABLE+.026])[1]).astype(int)
    near=pair[1][235:,275:535]
    hue,sat,value=hsv(near)
    if (np.count_nonzero((hue>=86)&(hue<129)&(sat>11))>1800 or
            np.count_nonzero((value<124)&(sat<72))>93):
        raise ValueError('Inconsistent foreground in second view')
    visible=yellow(pair[1])
    if v<352 and np.count_nonzero(visible[v-14:v+23,u-19:u+20])<12:
        raise ValueError('Missing block in second view')
    if np.count_nonzero(visible[230:,240:510])>630:
        raise ValueError('Unexpected yellow area')
    # A square can be pinched along either of its face normals.
    return xy,-41.


def bottle(pair):
    caps=[]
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
    cap_xy=stereo(caps,.159,.020,residual=1.6 if partial else 2.2)
    # Horizontal bottle, axis estimated from the two foreshortened views.
    angle=50.
    axis=np.array([np.cos(np.radians(angle)),np.sin(np.radians(angle))])
    return cap_xy-.036*axis,angle
