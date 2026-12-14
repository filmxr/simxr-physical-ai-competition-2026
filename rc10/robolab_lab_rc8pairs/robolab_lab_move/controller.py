"""Offline RoboLab bench motion in the 155 mm flange-tip frame."""
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from . import vision

CUP = 'Move the blue cup forward'
MARKER = 'Move the marker forward'
BLOCK = 'Move the yellow block forward'
BOTTLE = 'Put the bottle on the table'
ROUTES = {CUP:vision.cup, MARKER:vision.marker, BLOCK:vision.block, BOTTLE:vision.bottle}
DOWN = np.diag([1.,-1.,-1.])
HOME = np.array([.493,-.0566,.575])
HOME_ROT = Rotation.from_quat([-.99099,.0867,-.1002,-.01957]).as_matrix()


def trajectory(stages):
    last,rot = HOME,HOME_ROT
    for phase,xy,z,yaw,grip,n in stages:
        target = np.r_[xy,z]
        turn = Rotation.from_euler('z',yaw,degrees=True).as_matrix() @ DOWN
        interp = Slerp([0,1], Rotation.from_matrix([rot,turn]))
        t=np.arange(1,n+1,dtype=float)/n
        t=t*t*(3-2*t)
        for u,r in zip(t,interp(t).as_matrix()):
            yield phase, last+(target-last)*u, r, grip
        last,rot=target,turn


def carry(pick,goal,depth,yaw,*,lift=.27, release=None):
    if release is None:
        release=depth+.004
    return [
        ('align',pick,.333,yaw,0,45),
        ('descend',pick,depth,yaw,0,29),
        ('seat',pick,depth,yaw,0,6),
        ('close',pick,depth,yaw,1,13),
        ('lift',pick,lift,yaw,1,25),
        ('transfer',goal,lift,yaw,1,33),
        ('lower',goal,release,yaw,1,25),
        ('release',goal,release,yaw,0,12),
        ('retreat',goal,.337,yaw,0,26),
        ('settle',goal,.337,yaw,0,30),
    ]


def plan(prompt, views):
    if not isinstance(prompt,str) or prompt not in ROUTES:
        raise ValueError('Unsupported instruction')
    pair,swap=vision.ordered(views)
    xy,yaw=ROUTES[prompt](pair)
    far_limit = .540 if prompt==BOTTLE else .525
    if not (.245<xy[0]<far_limit and -.388<xy[1]<-.131):
        raise ValueError('Target outside calibrated working area')
    if prompt==CUP:
        # Pinch the upper wall with one pad inside the mouth.
        point=xy+[0,.040]
        stages=carry(point,point+[.16,0],.158,yaw,lift=.223)
    elif prompt==MARKER:
        # The cylindrical marker sits about 18 mm below the flange-tip
        # reference during the carry. Stop descent before unloading the
        # fingers. Opening under compression sends the barrel rolling.
        goal=xy+[.16,0]
        stages=carry(xy,goal,.128,yaw,lift=.202,release=.1345)
        stages.insert(7,('unload',goal,.1345,yaw,1,10))
    elif prompt==BLOCK:
        # Lift the square just clear of the surface. Keep the existing
        # face alignment and release, and bound the extended reach.
        if xy[0] <= .360 and xy[1] >= -.320:
            travel = min(.312, .640 - xy[0])
            stages=carry(xy,xy+[travel,0],.133,yaw,lift=.144,release=.138)
        else:
            stages=carry(xy,xy+[.16,0],.133,yaw,lift=.209,release=.138)
    elif prompt==BOTTLE:
        # The barrel is wider than the open jaws. Pinch below the cap.
        stages=carry(xy,xy+[0,.365],.174,yaw,lift=.311,release=.171)
        stages[5]=(*stages[5][:-1],57)
    return dict(swapped=swap,center=xy.tolist(),yaw=float(yaw)),trajectory(stages)
