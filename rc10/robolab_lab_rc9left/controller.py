"""Offline RoboLab bench motion in the 155 mm flange-tip frame."""
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from . import vision

CUP = 'Pick up the cup and put it on the left side of the table'
ROUTES = {CUP:vision.cup}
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


def plan(prompt, views):
    if not isinstance(prompt, str) or prompt != CUP:
        raise ValueError('Unsupported instruction')
    pair, swap = vision.ordered(views)
    xy, yaw = vision.cup(pair)
    if not (.370 < xy[0] < .495 and -.337 < xy[1] < -.222):
        raise ValueError('Cup outside the verified approach region')
    # One pad inside the mouth. Keep the tool vertical while pinching
    # the +Y wall, then translate left along the table.
    pick = xy + [0., .040]
    goal = np.array([xy[0], .345])
    stages = [
        ('align', pick, .333, yaw, 0, 45),
        ('descend', pick, .158, yaw, 0, 29),
        ('seat', pick, .158, yaw, 0, 6),
        ('close', pick, .158, yaw, 1, 13),
        ('lift', pick, .231, yaw, 1, 25),
        ('transfer', goal, .231, yaw, 1, 96),
        ('lower', goal, .162, yaw, 1, 28),
        ('pause', goal, .162, yaw, 1, 7),
        ('release', goal, .162, yaw, 0, 14),
        ('retreat', goal, .337, yaw, 0, 29),
        ('settle', goal, .337, yaw, 0, 30),
    ]
    return dict(swapped=swap, center=xy.tolist(), yaw=float(yaw)), trajectory(stages)
