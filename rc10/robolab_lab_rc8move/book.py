"""Two-view box check and wrist-guided corner pickup for a closed book."""
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from .controller import HOME, HOME_ROT, DOWN, BOOK as PROMPT
from .vision import TABLE, ordered, single, components, hsv, rgb640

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
    if prompt!=PROMPT:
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
                strategy="corner"),outlines[0]


def plan(prompt,views,wrist_rgb):
    """Experimental corner pinch. This is separate from the enabled routes."""
    from .controller import carry, trajectory
    info,xyz=_inspect(prompt,views,wrist_rgb)
    rect=cv2.minAreaRect(xyz[:,:2].astype('float32'))
    corners=cv2.boxPoints(rect)
    if not (.127<min(rect[1])<.17 and .176<max(rect[1])<.241):
        raise ValueError('Unrecognized book dimensions')
    j=np.argmax(corners[:,0])
    corner=corners[j]
    edges=corners[[(j+1)%4,(j-1)%4]]-corner
    direction=(edges/np.linalg.norm(edges,axis=1)[:,None]).sum(0)/np.sqrt(2.)
    yaw=float(np.degrees(np.arctan2(-direction[1],-direction[0])))
    # Both sides of the far corner must be visible in the wrist view.
    if abs(yaw)>14 or np.min(np.linalg.norm(xyz[:,:2]-corner,axis=1))>.006:
        raise ValueError('Unseen book corner')
    pick=corner+.025*direction
    if not (.463<pick[0]<.578 and -.362<pick[1]<-.224):
        raise ValueError('No verified corner approach')
    # Closing all the way down on the floor blocks the moving fingers.
    # A thin corner rotates up about the opposite edge. Follow its inward
    # arc to keep the near edges between the pads as the book pitches.
    # Finger closure in the vertical approach ejected the cover at about
    # 50 degrees. Pitch about the jaw axis with the rising corner, then
    # unwind gradually on the way down.
    def tilt(angle):
        return Rotation.from_euler('ZY',[yaw,-angle],degrees=True).as_matrix()@DOWN
    inward=direction*.053
    clear=pick+inward
    goal=np.array([.456,.260])
    stages=carry(pick,goal,.132,yaw,lift=.509,release=.152)
    stages[4:7]=[
        ('peel',pick+.18*inward,.214,tilt(18),1,16),
        ('pivot',clear,.338,tilt(42),1,22),
        ('lift',clear,.519,tilt(32),1,26),
        ('transfer',goal,.519,tilt(18),1,76),
        ('tip',goal,.307,tilt(12),1,32),
        ('lower',goal+[.080,0],.152,yaw,1,25),
    ]
    stages[-3:]=[('release',goal+[.080,0],.152,yaw,0,12),
                 ('retreat',goal+[.080,0],.351,yaw,0,28),
                 ('settle',goal+[.080,0],.351,yaw,0,41)]
    return dict(info,center=pick.tolist(),yaw=yaw),trajectory(stages)
