"""Offline RoboLab bench motion in the 155 mm flange-tip frame."""
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from . import vision

MARKER = 'Move the marker forward'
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
    if prompt != MARKER:
        raise ValueError('Unsupported instruction')
    pair, swap = vision.ordered(views)
    vision.clear_table(pair)
    xy, yaw = vision.marker(pair)
    if not (.245 < xy[0] < .525 and -.388 < xy[1] < -.131):
        raise ValueError('Target outside calibrated working area')

    # Turn at carry height, compensating the small clockwise skew seen
    # between the jaws and the barrel. Align the long axis with travel.
    goal = xy + [.16, 0.]
    turn = 1.7
    low = .1315
    stages = [
        ('align', xy, .333, yaw, 0, 45),
        ('descend', xy, .128, yaw, 0, 29),
        ('seat', xy, .128, yaw, 0, 6),
        ('close', xy, .128, yaw, 1, 13),
        ('lift', xy, .202, yaw, 1, 25),
        ('transfer', goal, .202, turn, 1, 42),
        ('lower', goal, .144, turn, 1, 22),
        ('land', goal, low, turn, 1, 16),
        ('unload', goal, low, turn, 1, 10),
        ('release', goal, low, turn, 0, 16),
        ('clear', goal, .155, turn, 0, 16),
        ('retreat', goal, .337, turn, 0, 26),
        ('settle', goal, .337, turn, 0, 45),
    ]
    return dict(swapped=swap, center=xy.tolist(), yaw=float(yaw)), trajectory(stages)
