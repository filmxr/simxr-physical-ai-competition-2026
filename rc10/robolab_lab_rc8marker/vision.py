"""Visual selection and table geometry for the bright laboratory, RGB only."""
import json
from pathlib import Path
import cv2
import numpy as np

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


def components(mask, area, region):
    x,y,x2,y2 = region
    _,labels,stats,centers = cv2.connectedComponentsWithStats(mask[y:y2,x:x2].astype(np.uint8))
    return [(centers[j]+[x,y], np.array(np.where(labels==j)).T[:,::-1]+[x,y])
            for j,(_,_,_,_,a) in enumerate(stats) if j and area[0]<=a<=area[1]]


def hsv(im):
    return cv2.split(cv2.cvtColor(im,cv2.COLOR_RGB2HSV))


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


def clear_table(pair):
    # Other laboratory tasks put the same marker beside a pale blue glass
    # or tray. Require the opposite part of the tabletop to be clear.
    for patch in (pair[0][176:315,129:251], pair[1][179:275,225:311]):
        blue = patch[:,:,2].astype(np.int16) - patch[:,:,0]
        if np.count_nonzero(blue > 5) > 200:
            raise ValueError('Additional vessel or tray visible')
