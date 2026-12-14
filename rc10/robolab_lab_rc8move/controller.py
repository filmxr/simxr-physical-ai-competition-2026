"""Offline RoboLab bench motion in the 155 mm flange-tip frame."""
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from . import vision

CUP = 'Move the blue cup forward'
BOTTLE = 'Put the bottle on the table'
BOXES = 'Unstack the boxes on the table'
BOOK = 'Pick up the book from the box and put it on the table'
ROUTES = (CUP,BOTTLE,BOOK,BOXES)
DOWN = np.diag([1.,-1.,-1.])
HOME = np.array([.493,-.0566,.575])
HOME_ROT = Rotation.from_quat([-.99099,.0867,-.1002,-.01957]).as_matrix()


def trajectory(stages):
    last,rot = HOME,HOME_ROT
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


def plan(prompt, views, *, wrist=None):
    if not isinstance(prompt,str) or prompt not in ROUTES:
        raise ValueError('Unsupported instruction')
    if prompt==BOOK:
        from .book import plan as book_plan
        return book_plan(prompt,views,wrist)
    pair,swap=vision.ordered(views)
    if prompt==BOXES:
        from .boxes import plan_boxes
        return plan_boxes(pair,swap)
    xy,yaw=(vision.cup if prompt==CUP else vision.bottle)(pair)
    far_limit = .540 if prompt==BOTTLE else .525
    if not (.245<xy[0]<far_limit and -.388<xy[1]<-.131):
        raise ValueError('Target outside calibrated working area')
    if prompt==CUP:
        # Pinch the upper wall with one pad inside the mouth.
        point=xy+[0,.040]
        stages=carry(point,point+[.16,0],.158,yaw,lift=.223)
    elif prompt==BOTTLE:
        # The barrel is wider than the open jaws. Pinch below the cap.
        # Keep the pads clear of the shoulder. The bottle swings about
        # its neck. Even fully vertical it extends ~275 mm below the grip.
        axis=np.array([np.cos(np.deg2rad(yaw)),np.sin(np.deg2rad(yaw))])
        pick=xy+.015*axis
        goal=pick+[-.018,.383]
        stages=carry(pick,goal,.158,yaw,lift=.466,release=.150)
        stages[4]=(*stages[4][:-1],56)
        stages[5]=(*stages[5][:-1],64)
        stages[6]=(*stages[6][:-1],69)
        stages.insert(7,('unload',goal,.150,yaw,1,14))
        stages[-1]=(*stages[-1][:-1],92)
    return dict(swapped=swap,center=xy.tolist(),yaw=float(yaw)),trajectory(stages)
