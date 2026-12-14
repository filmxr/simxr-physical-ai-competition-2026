"""RoboLab laboratory motion plans in the native DROID eef_frame, metres."""
from pathlib import Path
import json

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp

FLIP = 'Flip the cup over'
SEPARATE = 'Unstack the cups'
NEST = 'Stack the cups inside the bowl'
BOXES = 'Unstack the boxes on the table'
PLATE = 'Flip over the plate'
ROUTES = (FLIP, SEPARATE, NEST, BOXES, PLATE)
HERE = Path(__file__).parent
CAMERAS = np.array(json.loads((HERE/'cameras.json').read_text()))
MATRICES = Rotation.from_rotvec(CAMERAS[:, :3]).as_matrix()
DOWN = np.array([[0., -1., 0.], [-1., 0., 0.], [0., 0., -1.]])
HOME = np.array([.46619,-.04889,.70892])
INITIAL = Rotation.from_matrix([[-.17576,-.96489,.19520],[-.98420,.16792,-.05616],
                                [.02141,-.20199,-.97915]]).as_matrix()
HANDS = tuple(cv2.imread(str(HERE/f'hand{i}.png'),0) for i in range(2))
TABLE = .105
# Midpoint of the finger pads below the Robotiq mounting frame.
PAD = .130


def project(xyz):
    xyz = np.atleast_2d(xyz)
    a = xyz @ MATRICES.transpose(0, 2, 1) + CAMERAS[:, None, 3:6]
    return a[:, :, :2] / a[:, :, 2:] * CAMERAS[:, None, 6:] + [639.5, 359.5]


def rgb(image):
    if isinstance(image, bytes):
        if not image:
            raise ValueError('missing shoulder')
        a = cv2.imdecode(np.frombuffer(image, np.uint8), cv2.IMREAD_COLOR)
        if a is None:
            raise ValueError('invalid JPEG')
        image = a[:, :, ::-1]
    if not isinstance(image,np.ndarray) or image.dtype != np.uint8 or image.shape not in ((360,640,3),(720,1280,3)):
        raise ValueError('expected RGB shoulders')
    return cv2.resize(image,(1280,720)) if image.shape[0]==360 else image


def ordered(images):
    pair = tuple(rgb(v) for v in images)
    if len(pair)!=2:
        raise ValueError('expected two shoulders')
    sides = []
    for im in pair:
        # White lab wall and opposing robot bases at reset. Independently
        # require the gripper silhouette in the expected projected region.
        gray = cv2.cvtColor(im,cv2.COLOR_RGB2GRAY)
        cap=cv2.resize(gray,(640,360))[:122,300:405]
        scores=[cv2.minMaxLoc(cv2.matchTemplate(cap,h,cv2.TM_CCOEFF_NORMED))[1] for h in HANDS]
        i=int(np.argmax(scores))
        wall=im[45:315,865:1060] if i else im[45:320,85:485]
        if (scores[i]<.58 or scores[i]-scores[1-i]<.065 or
                wall.mean()<112 or wall.std()>38 or np.ptp(wall.mean((0,1)))>32):
            raise ValueError('lab background or hand mismatch')
        sides.append(i)
    if sides == [0,1]:
        return pair,False
    if sides == [1,0]:
        return pair[::-1],True
    raise ValueError('duplicate shoulders')


def mask(hsv, color):
    low, high = dict(blue=(86,109), orange=(5,19), yellow=(22,36),
                     purple=(110,157), red=(170,5))[color]
    h,s,v = cv2.split(hsv)
    hue = (h>=low)&(h<=high) if low<high else (h>=low)|(h<=high)
    valid = hue & (s>82) & (v>32)
    valid[:330] = False
    valid[:,:295] = False
    return valid.astype(np.uint8)


def worktop(pair):
    """Keep the color search above the projected near edge of the table.

    Both cameras can see through the space below the front of the bench.
    Preserve the wall and gripper checks on the full unmasked RGB frames.
    """
    edges = project([[.16, -.60, TABLE], [.16, .60, TABLE]])
    result = []
    for image, (a, b) in zip(pair, edges):
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        edge_y = a[1] + (np.arange(hsv.shape[1]) - a[0]) * (b[1]-a[1]) / (b[0]-a[0])
        hsv[np.arange(hsv.shape[0])[:, None] > edge_y] = 0
        result.append(hsv)
    return result


def component(m, minimum):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m)
    valid = [i for i in range(1,n) if stats[i,-1]>=minimum]
    if len(valid)!=1:
        raise ValueError('missing or ambiguous landmark')
    i,=valid
    x,y,w,h,area = stats[i]
    if area/(w*h)<.36 or x<=295 or y<=330 or x+w>=1279:
        raise ValueError('partial landmark')
    return np.array([x,y,w,h],float)


def triangulate(pixels, z, tol=9):
    def residual(xy):
        return (project(np.r_[xy,z])[:,0]-pixels).ravel()
    result=least_squares(residual,[.48,0.])
    x,y=result.x
    if max(abs(result.fun))>tol or not (.27<x<.70 and -.36<y<.39):
        raise ValueError('stereo mismatch or outside reach')
    return result.x


def cup(hsv, color='blue', layered=False):
    height,radius = {'blue':(.069,.046),'orange':(.063,.046),'yellow':(.060,.037)}[color]
    pixels=[]
    for i,im in enumerate(hsv):
        m=mask(im,color)
        if color=='blue':
            purple=mask(im,'purple')
            orange=mask(im,'orange')
            if layered:
                m = cv2.morphologyEx(m | purple | orange,cv2.MORPH_CLOSE,np.ones((7,7),np.uint8))
            elif purple.sum()>100:
                raise ValueError('unexpected inner cup')
        x,y,w,h=component(m,850)
        if not (38<w<151 and .81<h/w<1.53):
            raise ValueError('implausible cup')
        if layered:
            a,b,c,d = np.rint([x,y,w,h*.48]).astype(int)
            # The outer rim hides most of the thin middle band from the
            # far shoulder. Require a stronger band in the closer view.
            band = orange[b:b+d,a:a+c]
            inner = purple[b:b+d,a:a+c]
            if (band.sum()<w*(1.5 if i else .52) or inner.sum()<w*2
                    or np.count_nonzero(band.any(axis=0)) < w*(.45 if i else .22)):
                raise ValueError('missing stacked rims')
        # The top of the bounding rectangle is the far side of the
        # opening. Correct foreshortening using the measured viewing ray.
        ray=MATRICES[i].T @ np.r_[([x+w*.5,y]-np.array([639.5,359.5]))/CAMERAS[i,6],1.]
        pixels.append([x+(w-1)*.5,y+w*.5*abs(ray[2])/np.linalg.norm(ray)])
    z=TABLE+height+(.006 if layered else 0)
    xy=triangulate(pixels,z)
    scale=project([np.r_[xy,z],np.r_[xy+[radius,0],z],np.r_[xy+[0,radius],z]])
    widths=2*np.linalg.norm(scale[:,1:,0]-scale[:,:1,0],axis=1)
    for i,im in enumerate(hsv):
        measured=component(mask(im,color),850)[2]
        if abs(measured/widths[i]-1)>.25:
            raise ValueError('cup size mismatch')
    return xy


def red_rim(hsv,large):
    # Fit the complete horizontal rim in 3D from both apparent widths,
    # left extrema and high points. The near view may crop the base.
    boxes=np.array([component(mask(h,'red'),1400) for h in hsv])
    angle=np.linspace(0,2*np.pi,144,endpoint=False)
    circle=np.stack([np.cos(angle),np.sin(angle)],axis=1)
    def error(p):
        x,y,r,z=p
        uv=project(np.c_[[x,y]+r*circle,np.full(len(angle),z)])
        return (np.c_[uv.min(1),np.ptp(uv[:,:,0],axis=1)]-boxes[:,:3]).ravel()
    fit=least_squares(error,[.48,-.20,.105,.148])
    x,y,r,z=fit.x
    radius,level=(.127,.128) if large else (.078,.157)
    if (max(abs(fit.fun))>7 or abs(r-radius)>.009 or abs(z-level)>.012
            or not (.31<x<.67 and -.355<y<.31)):
        raise ValueError('inconsistent dish geometry')
    return fit.x[:2]


def center_blue(hsv, seed):
    # Locate the cup barrel for a side grasp. A box midpoint through the
    # opening alone is biased toward the far edge in the closer camera.
    bounds = np.array([component(mask(h, 'blue'), 850) for h in hsv])
    target = bounds[:, :2] + (bounds[:, 2:]-1)*.5
    theta = np.linspace(0, 2*np.pi, 96, endpoint=False)
    circle = np.c_[np.cos(theta), np.sin(theta)]
    barrel = np.vstack([np.c_[circle*r, np.full(len(theta), z)]
                        for r,z in [(.0405,.106), (.0455,.175)]])
    def error(xy):
        uv = project(barrel + np.r_[xy, 0.])
        return (.5*(uv.min(1)+uv.max(1)) - target).ravel()
    fit = least_squares(error, seed)
    if max(abs(fit.fun)) > 5 or np.linalg.norm(fit.x-seed) > .010:
        raise ValueError('inconsistent cup silhouette')
    return fit.x


def rot(axis,deg):
    return Rotation.from_euler(axis,deg,degrees=True).as_matrix()


class PathBuilder:
    def __init__(self):
        self.pos,self.turn = HOME,INITIAL
        self.steps=[]

    def go(self,phase,pos,turn,grip,n):
        end=np.array(pos)
        interp=Slerp([0,1],Rotation.from_matrix(np.stack([self.turn,turn])))
        t=np.arange(1,n+1)/n
        t=t*t*(3-2*t)
        for f,r in zip(t,interp(t).as_matrix()):
            self.steps.append((phase,self.pos+(end-self.pos)*f,r,grip))
        self.pos,self.turn=end,turn

    def hold(self,phase,grip,n):
        self.go(phase,self.pos,self.turn,grip,n)

    def tip(self,phase,point,turn,grip,n):
        self.go(phase,point-PAD*turn[:,2],turn,grip,n)


def flip_path(xy):
    b=PathBuilder()
    # Approach the barrel from the side below the overhanging lip. Keep
    # both fingers outside so neither can catch inside the inverted cup.
    if not (.36 < xy[0] < .54 and -.33 < xy[1] < -.19):
        raise ValueError('insufficient side approach clearance')
    start=rot('z',-90)@rot('y',-77)@DOWN
    point=np.r_[xy,.137]
    center=point-.136*start[:,2]
    away=center-.098*start[:,2]
    b.go('align',away+[0,0,.135],start,0,60)
    b.go('descend',away,start,0,30)
    b.go('insert',center,start,0,31)
    b.hold('seat',0,8)
    b.hold('close',1,24)
    high=center+[0,0,.135]
    b.go('lift',high,start,1,36)
    for i in range(1,61):
        turn=start@rot('z',-180*i/60)
        b.go('roll',high,turn,1,1)
    # Reduce the residual tilt while maintaining wrist clearance.
    end=rot('z',-90)@rot('y',-82)@DOWN@rot('z',-180)
    place=np.r_[xy,.162]-.136*end[:,2]
    b.go('lower',place,end,1,36)
    b.hold('seat',1,6)
    b.hold('release',0,21)
    b.go('exit',place-.109*end[:,2],end,0,29)
    b.go('retreat',b.pos+[0,0,.135],end,0,24)
    return b.steps


def plan(prompt, images):
    if not isinstance(prompt,str) or prompt not in ROUTES:
        raise ValueError('unsupported instruction')
    pair,swap=ordered(images)
    hsv=worktop(pair)
    if prompt==FLIP:
        xy=center_blue(hsv,cup(hsv))
        if any(mask(view,c).sum()>300 for view in hsv for c in ('yellow','orange','red')):
            raise ValueError('single cup required')
        landmarks={'blue':xy}
        path=flip_path(xy)
    elif prompt==SEPARATE:
        from .nesting import separate
        xy=cup(hsv,layered=True)
        landmarks={'stack':xy}
        path=separate(PathBuilder(),DOWN,xy)
    elif prompt==NEST:
        from .nesting import nest
        landmarks={c:cup(hsv,c) for c in ('blue','orange','yellow')}
        landmarks['bowl']=red_rim(hsv,False)
        if min(np.linalg.norm(a-b) for i,a in landmarks.items() for j,b in landmarks.items() if i!=j)<.136:
            raise ValueError('insufficient clearance')
        path=nest(PathBuilder(),DOWN,landmarks)
    elif prompt==BOXES:
        from .boxes import estimate,unstack
        pose=estimate(pair,project)
        landmarks={'lids':pose}
        path=unstack(PathBuilder(),DOWN,pose)
    elif prompt==PLATE:
        from .plate import turn_over
        xy=red_rim(hsv,True)
        landmarks={'plate':xy}
        path=turn_over(PathBuilder(),xy)
    path.extend([("settle",*path[-1][1:])]*36)
    return dict(swapped=swap,landmarks={k:v.tolist() for k,v in landmarks.items()}),iter(path)
