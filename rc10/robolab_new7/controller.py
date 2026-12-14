"""Laboratory DROID paths in the 155 mm flange-tip frame, in metres."""
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from . import vision

MARKER='Put the marker in the glass'
PEN='Pick up the pen and put it on the table'
DRAWER='Close the drawer'
ROUTES={MARKER:vision.marker,PEN:vision.pen,DRAWER:vision.drawer}
HOME_Q=np.array([-.029,-.267,-.052,-1.645,-.054,1.579,.089])
HOME=np.array([.493,-.0566,.575])
HOME_ROT=Rotation.from_quat([-.99099,.0867,-.1002,-.01957]).as_matrix()


def trajectory(stages):
    last,rot=HOME,HOME_ROT
    for phase,xy,z,yaw,grip,n,*tilt in stages:
        target=np.r_[xy,z]
        turn=Rotation.from_euler('ZY',[yaw,tilt[0] if tilt else 0],degrees=True).as_matrix() @ np.diag([1.,-1.,-1.])
        if len(tilt)==2:
            turn=Rotation.from_rotvec(np.r_[vision.CROSS,0.]*np.radians(tilt[1])).as_matrix() @ turn
        interp=Slerp([0,1],Rotation.from_matrix([rot,turn]))
        t=np.arange(1,n+1,dtype=float)/n
        t=t*t*(3-2*t)
        for u,r in zip(t,interp(t).as_matrix()):
            yield phase,last+(target-last)*u,r,grip
        last,rot=target,turn


def grasp(pick,z,yaw):
    return [('align',pick,.326,yaw,0,45),
            ('descend',pick,z,yaw,0,35),
            ('seat',pick,z,yaw,0,7),
            ('close',pick,z,yaw,1,16),
            ('secure',pick,z,yaw,1,12)]


def insert(xy,goal,yaw):
    # Grip a little off centre so the long end hangs towards the opening.
    pick=xy+.010*np.array([np.cos(np.radians(yaw)),np.sin(np.radians(yaw))])
    angle=-16.
    radial=np.array([np.cos(np.radians(angle)),np.sin(np.radians(angle))])
    crest=goal-.010*radial
    drop=goal+.009*radial
    return grasp(pick,.126,yaw)+[
        ('lift',pick,.336,yaw,1,45),
        ('swing',[.482,.065],.358,-21,1,58,-26),
        ('turn',crest,.353,angle,1,58,-55),
        ('insert',drop,.284,angle,1,27,-55),
        ('wait',drop,.284,angle,1,9,-55),
        ('release',drop,.284,angle,0,17,-55),
        ('clear',crest,.355,angle,0,26,-55),
        ('retreat',[.46,.092],.371,-20,0,54,-22),
        ('settle',[.46,.092],.371,-20,0,35,-22)]


def extract(xy,goal,yaw):
    # Close across the lean above the rim, then lift completely clear.
    return grasp(xy,.218,yaw)+[
        ('lift',xy,.357,yaw,1,40),
        ('carry',goal,.357,yaw,1,52),
        ('lower',goal,.198,yaw,1,37),
        ('rest',goal,.198,yaw,1,7),
        ('release',goal,.198,yaw,0,17),
        ('retreat',goal,.347,yaw,0,36),
        ('settle',goal,.347,yaw,0,42)]


def shut(handle,end,yaw):
    # Use the middle-row pitch from the sibling drawer path. In this
    # tip frame the 140 mm palm offset is already covered by 136.8 mm.
    # Roll away from the closed upper bar while the pads stay on the rail.
    ready=handle+.070*vision.RAIL
    withdraw=end+.099*vision.RAIL
    stages=[('outside',ready,.405,46),
            ('lineup',ready,.319,21),
            ('stroke',end,.319,78),
            ('brake',end,.319,7),
            ('withdraw',withdraw,.319,24),
            ('clear',ready,.405,33),
            ('settle',ready,.405,32)]
    return [(name,point,z,yaw,1,ticks,0,-17) for name,point,z,ticks in stages]


def plan(prompt,views):
    if not isinstance(prompt,str) or prompt not in ROUTES:
        raise ValueError('Unsupported instruction')
    pair,swap=vision.ordered(views)
    xy,goal,yaw=ROUTES[prompt](pair)
    stages={MARKER:insert,PEN:extract,DRAWER:shut}[prompt](xy,goal,yaw)
    return dict(swapped=swap,center=xy.tolist(),goal=goal.tolist(),yaw=yaw),trajectory(stages)
