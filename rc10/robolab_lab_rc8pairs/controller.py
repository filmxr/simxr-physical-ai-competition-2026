"""Close the middle drawer from live shoulder images in the laboratory."""
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from . import vision

DRAWER = 'Close the drawer'
HOME_Q = np.array([-.029,-.267,-.052,-1.645,-.054,1.579,.089])
HOME = np.array([.493,-.0566,.575])
HOME_ROT = Rotation.from_quat([-.99099,.0867,-.1002,-.01957]).as_matrix()


def trajectory(handle, end, yaw):
    # Pitch the wrist away from the adjacent closed bar. In the 155 mm
    # tip frame the closed pads lead the tool by about 18.5 mm on the rail.
    pitch = Rotation.from_rotvec(np.r_[vision.CROSS,0.]*np.radians(-17))
    down = Rotation.from_euler('z',yaw,degrees=True).as_matrix() @ np.diag([1.,-1.,-1.])
    turn = pitch.as_matrix() @ down
    ready = handle + .070*vision.RAIL
    # Preserve the main stroke. Ease the final 16 mm into the stop at
    # less than 1.5 mm per tick before unloading along the same rail.
    stages = [
        ('outside',ready,.405,46),
        ('lineup',ready,.319,21),
        ('stroke',end+.016*vision.RAIL,.319,78),
        ('seat',end,.319,17),
        ('brake',end,.319,7),
        ('withdraw',end+.099*vision.RAIL,.319,24),
        ('clear',ready,.405,33),
        ('settle',ready,.405,32),
    ]
    last,rot = HOME,HOME_ROT
    for phase,xy,z,n in stages:
        target = np.r_[xy,z]
        interp = Slerp([0,1], Rotation.from_matrix([rot,turn]))
        t = np.arange(1,n+1,dtype=float)/n
        t = t*t*(3-2*t)
        for u,r in zip(t,interp(t).as_matrix()):
            yield phase,last+(target-last)*u,r,1
        last,rot = target,turn


def plan(prompt, views):
    if not isinstance(prompt,str) or prompt != DRAWER:
        raise ValueError('Unsupported instruction')
    pair,swap = vision.ordered(views)
    handle,end,yaw = vision.drawer(pair)
    info = dict(swapped=swap,center=handle.tolist(),goal=end.tolist(),yaw=yaw)
    return info, trajectory(handle,end,yaw)
