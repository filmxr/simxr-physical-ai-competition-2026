"""Two-view box check and wrist-guided edge roll for a closed book."""
import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from .vision import TABLE, ordered, single, components, hsv, rgb640

BOOK = 'Pick up the book from the box and put it on the table'
ROUTES = (BOOK,)
DOWN = np.diag([1.,-1.,-1.])
HOME = np.array([.493,-.0566,.575])
HOME_ROT = Rotation.from_quat([-.99099,.0867,-.1002,-.01957]).as_matrix()


def trajectory(stages,last=HOME,rot=HOME_ROT):
    for phase,xy,z,yaw,grip,n in stages:
        target = np.r_[xy,z]
        turn = (Rotation.from_euler('z',yaw,degrees=True).as_matrix() @ DOWN
                if np.isscalar(yaw) else yaw)
        interp = Slerp([0,1], Rotation.from_matrix([rot,turn]))
        t=np.arange(1,n+1,dtype=float)/n
        t=t*t*(3-2*t)
        for u,r in zip(t,interp(t).as_matrix()):
            yield phase, last+(target-last)*u, r, grip
        last,rot=target,turn


APERTURE=.085


def wrist():
    """Unproject from stock DROID wrist at the optically checked home pose."""
    base_offset=Rotation.from_quat([-.5,.5,-.5,.5]).as_matrix()
    camera_offset=Rotation.from_quat([.570,.576,-.409,-.420]).as_matrix()
    base=HOME_ROT@Rotation.from_euler('z',90,degrees=True).as_matrix()@base_offset.T
    pos=HOME-HOME_ROT[:,2]*(.155-.018174023)+base@np.array([.011,-.031,-.074])
    mat=base@camera_offset@np.diag([1.,-1.,-1.])
    return pos,mat


def _inspect(prompt,views,wrist_rgb):
    if prompt!=BOOK:
        raise ValueError('Unsupported book instruction')
    pair,swap=ordered(views)
    # Both box projections are required. The wrist supplies cover evidence.
    for i,im in enumerate(pair):
        h,s,v=hsv(im)
        _,pts=single(components((h>85)&(h<120)&(s>9)&(v>124),(5900,33500),(210,132,631,360)))
        w,b=np.ptp(pts,axis=0)
        if not (110+115*i < w < 205+155*i and 51 < b < 148):
            raise ValueError('Unclear box')
    h,s,v=hsv(rgb640(wrist_rgb))
    _,pts=single(components((h>=105)&(h<138)&(s>60)&(v>38),(6000,25000),(0,0,640,360)))
    if pts[:,1].max()>184 or pts[:,0].max()>330:
        raise ValueError('Unexpected cover location')
    p,m=wrist()
    rays=np.c_[(pts-[319.5,179.5])*(5.376/(640*2.8)),np.ones(len(pts))]@m.T
    measurements=[]
    outlines=[]
    for z in [TABLE+.020,TABLE+.054]:
        xyz=p+rays*((z-p[2])/rays[:,2:3])
        center,sides,_=cv2.minAreaRect(xyz[:,:2].astype('float32'))
        outlines.append(xyz[:,:2])
        measurements.append(dict(plane=z,xy=center,width=min(sides),length=max(sides)))
    return dict(swapped=swap,cover=measurements,aperture=APERTURE,
                strategy="two-pad roll, vertical unload, observed thickness regrasp"),outlines[0]


# The frozen box is 382 mm inside along the book's long direction.
# Use the home wrist fit as the origin. The near inner wall is 188 mm
# ahead of the cover centre in this layout. A translation moves both.
AXIS = -41.0
OUT = np.array([np.cos(np.deg2rad(AXIS)),np.sin(np.deg2rad(AXIS))])
ACROSS = np.array([-OUT[1],OUT[0]])
FLOOR = TABLE + .004
LENGTH = .212
PAD = .011
LOW = FLOOR + .0175
PARK = .426


def plan(prompt,views,*,wrist):
    info,xyz=_inspect(prompt,views,wrist)
    rect=cv2.minAreaRect(np.float32(xyz))
    center=np.array(rect[0])
    if not (.141 < min(rect[1]) < .16 and .201 < max(rect[1]) < .224):
        raise ValueError('Unrecognized book dimensions')
    box=cv2.boxPoints(rect)
    delta=np.roll(box,-1,axis=0)-box
    long=delta[np.argmax(np.linalg.norm(delta,axis=1))]
    if abs(long@OUT)/np.linalg.norm(long)<np.cos(np.deg2rad(8)):
        raise ValueError('Unexpected cover orientation')
    if not (.403<center[0]<.443 and -.298<center[1]<-.256):
        raise ValueError('Outside calibrated workspace')
    return dict(info,center=center.tolist(),yaw=AXIS),motion(center)


def down(yaw):
    return Rotation.from_euler('z',yaw,degrees=True).as_matrix()@DOWN


def motion(center):
    wall=np.asarray(center)-.188*OUT
    def push(d):
        # Distances measured to the side of each open pad, not its TCP.
        return wall+(d+PAD)*OUT
    # The first slide left a 0.62 degree skew across the two pad edges.
    # Lead with that side while keeping translation normal to the wall.
    square=AXIS+.58
    seat=LENGTH-.00045
    yield from trajectory([
        ('align',push(.316),.335,square,0,45),
        ('approach',push(.316),LOW,square,0,40),
        ('level',push(.316),LOW,square,0,8),
        ('square',push(.231),LOW,square,0,42),
        ('seat',push(seat),LOW,square,0,21),
    ])
    # The upper opposite edge runs against the inside wall. Build
    # pressure as the pad rises, while the supported end squares up.
    theta=np.deg2rad(85.7)
    for u in np.arange(1,111)/110:
        angle=theta*(.56*u+.44*u*u*(3-2*u))
        c,s=np.cos(angle),np.sin(angle)
        preload=.0032*(1-np.exp(-LENGTH*s/.024))
        d=seat*c+.0085*s-preload
        z=FLOOR+.007+.0105*c+LENGTH*s
        yield 'roll',np.r_[push(d),z],down(square),0
    # At high angles the pad ends contact the top, approximately 15 mm
    # inside its outer edge. Bring the centre of mass over the base before
    # unloading. Pulling back horizontally would peel the book off the wall.
    yield from trajectory([
        ('stand',push(.0185),.324,square,0,8),
        ('balance',push(.003),.3315,square,0,17),
        ('unload',push(.003),.389,square,0,16),
        ('observe',push(.175),PARK,AXIS,0,30),
        ('inspect',push(.175),PARK,AXIS,0,12),
    ],np.r_[push(d),z],down(square))
    yield from take(wall+.006*OUT, push(.175))


def take(grasp,park):
    # Reorient at clear height, then descend with the opening across
    # the thin faces. The lowest closed pad stays above the rim.
    yaw=AXIS+90
    carry=grasp+.032*OUT
    tilt=Rotation.from_euler('x',-26,degrees=True).as_matrix()@DOWN
    yield from trajectory([
        ('reorient',grasp,PARK,yaw,0,39),
        ('descend',grasp,.316,yaw,0,25),
        ('close',grasp,.316,yaw,1,9),
        ('ease',grasp+.008*OUT,.322,yaw,1,10),
        ('lift',carry,.494,yaw,1,40),
        ('transfer',[.414,.192],.494,0,1,68),
        ('tip',[.414,.285],.354,tilt,1,36),
        ('lower',[.414,.285],.306,tilt,1,16),
        ('release',[.414,.285],.306,tilt,0,12),
        ('retreat',[.414,.255],.45,0,0,32),
        ('settle',[.414,.255],.45,0,0,40),
    ],np.r_[park,PARK],down(AXIS))


def raised(pair,center):
    """Check for a full-width upright cover above the rim, then fit
    its centre across the box. Work only with the two live JPEG views.
    """
    wall=np.asarray(center)-.188*OUT
    def pixels(im):
        h,s,v=hsv(im)
        return (h>=103)&(h<=139)&(s>64)&(v>33)
    # The broad face is visible from camera 0. Camera 1 looks nearly
    # along it, so it only needs to corroborate a narrow blue strip.
    front=pixels(pair[0])
    profile=pixels(pair[1])
    if np.count_nonzero(profile[198:250,285:374])<23:
        return None
    found=components(front,(560,2800),(372,156,501,212))
    if len(found)!=1:
        return None
    _,pts=found[0]
    width,height=np.ptp(pts,axis=0)
    if not (48<=width<=74 and 18<=height<=42 and 170<=pts[:,1].min()<=186):
        return None
    # Home stereo calibration, projected in the frontal shoulder at the
    # height of the raised edge. Local scale is about 0.4 px per mm.
    r=Rotation.from_quat([-.26618937,.62568179,.67462483,-.28730969]).as_matrix()
    optical=(np.r_[wall,.322]-[-.053395,.587665,.376055])@r
    expected=319.5-315.253*optical[0]/optical[2]
    dx=(expected-(pts[:,0].min()+pts[:,0].max())*.5)/400.
    if abs(dx)>.032:
        return None
    return wall+.006*OUT+dx*ACROSS
