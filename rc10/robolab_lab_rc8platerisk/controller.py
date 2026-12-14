"""RoboLab laboratory motion plans in the native DROID eef_frame, metres."""
from pathlib import Path
import json

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp

PLATE = 'Flip over the plate'
ROUTES = (PLATE,)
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


def red_mask(hsv):
    h,s,v = cv2.split(hsv)
    hue = (h>=170)|(h<=5)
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


def red_rim(hsv):
    # Fit the complete horizontal rim in 3D from both apparent widths,
    # left extrema and high points. The near view may crop the base.
    boxes=np.array([component(red_mask(h),1400) for h in hsv])
    angle=np.linspace(0,2*np.pi,144,endpoint=False)
    circle=np.stack([np.cos(angle),np.sin(angle)],axis=1)
    def error(p):
        x,y,r,z=p
        uv=project(np.c_[[x,y]+r*circle,np.full(len(angle),z)])
        return (np.c_[uv.min(1),np.ptp(uv[:,:,0],axis=1)]-boxes[:,:3]).ravel()
    fit=least_squares(error,[.48,-.20,.105,.148])
    x,y,r,z=fit.x
    radius,level=(.127,.128)
    # Mixing one shoulder from a shifted plate with the other start
    # displaced the fitted rim height by at least 8 mm. Matched pairs
    # stayed within 3 mm of the horizontal rim plane.
    if (max(abs(fit.fun))>4 or abs(r-radius)>.005 or abs(z-level)>.005
            or not (.31<x<.67 and -.355<y<.31)):
        raise ValueError('inconsistent dish geometry')
    return fit.x[:2]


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


def turn_over(b,xy,yaw=-12):
    level=rot('z',yaw)@rot('x',-90)@DOWN
    axis=level[:,2]
    # Pitch the wrist above the table so the lower fingertip can run
    # along the surface beneath the raised rim.
    approach=rot('z',yaw)@rot('x',-68)@DOWN
    near=np.r_[xy,.156]-.120*axis
    away=near-.070*axis
    b.tip('align',away+[0,0,.174],approach,0,65)
    b.tip('descend',away,approach,0,36)
    b.tip('insert',near,approach,0,31)
    b.hold('seat',0,6)
    b.hold('close',1,23)
    # The earlier arc pressed the disk down as it approached vertical.
    # Trace the measured pad-to-support distance. Bias the supporting
    # edge inward while the plate is still light on that edge. This keeps
    # the landing away from the table boundary and the elbow off its limit.
    start = np.deg2rad(4)
    for i in range(1, 89):
        f = i / 88
        angle = start + np.deg2rad(121) * f
        u = min(f / .64, 1.)
        inward = .088 * u * u * (3 - 2*u)
        advance = (.280 * (np.cos(start) - np.cos(angle))
                   + .019 * (np.sin(angle) - np.sin(start)) - inward)
        rise = (.278 * (np.sin(angle) - np.sin(start))
                + .030 * (np.cos(angle) - np.cos(start)))
        point = near + axis * advance + [0, 0, rise]
        turn = rot('z',yaw) @ rot('x',-68 + 97*f) @ DOWN
        b.tip('pivot',point,turn,1,1)
    # Open in place before the hand retreats from the descending edge.
    b.hold('release',0,16)
    clear = rot('z',yaw) @ rot('x',8) @ DOWN
    b.tip('clear',point-.085*axis+[0,0,.080],clear,0,27)
    b.go('retreat',b.pos-.115*axis,clear,0,23)
    return b.steps


def plan(prompt, images):
    if not isinstance(prompt,str) or prompt != PLATE:
        raise ValueError('unsupported instruction')
    pair,swap=ordered(images)
    hsv=worktop(pair)
    xy=red_rim(hsv)
    if not (.410 < xy[0] < .463 and -.288 < xy[1] < -.230):
        raise ValueError('rim outside supported approach')
    for i,view in enumerate(hsv):
        red = red_mask(view)
        # Both views must show a broad, solid red dish. The near view
        # can crop the front rim. Reject an occupied plate or clutter.
        x,y,w,h = component(red,1400).astype(int)
        if not ((.235 < h/w < .33) if i==0 else (.32 < h/w < .52)):
            raise ValueError('dish profile')
        if red[y:y+h,x:x+w].mean() < .69:
            raise ValueError('partial plate')
        area = view[475 if i else 415:,485:1000]
        _,s,v = cv2.split(area)
        other = red[475 if i else 415:,485:1000] == 0
        if np.count_nonzero(other & (v>10) & ((v<125) | (s>65))) > 520:
            raise ValueError('plate or approach is occupied')
    path=turn_over(PathBuilder(),xy)
    path.extend([("settle",*path[-1][1:])]*36)
    return dict(swapped=swap,landmarks={'plate':xy.tolist()}), iter(path)
