"""Fit two rectangular lids to calibrated edge maps and push the upper bin."""
import json
from pathlib import Path
from scipy.spatial.transform import Rotation
import cv2
import numpy as np

CAMERAS = np.array(json.loads(Path(__file__).with_name('box_cameras.json').read_text()))
MATRICES = Rotation.from_rotvec(CAMERAS[:, :3]).as_matrix()


def project(xyz):
    xyz=np.atleast_2d(xyz)
    a=xyz@MATRICES.transpose(0,2,1)+CAMERAS[:,None,3:6]
    return a[:,:,:2]/a[:,:,2:]*CAMERAS[:,None,6:]+[639.5,359.5]



def corners(p):
    x,y,a=p.T
    along=np.stack([np.cos(a),np.sin(a)],axis=1)*.211
    across=np.stack([-np.sin(a),np.cos(a)],axis=1)*.151
    origin=np.stack([x,y],axis=1)
    return np.stack([origin+i*along+j*across for i,j in [(1,1),(-1,1),(-1,-1),(1,-1)]],axis=1)


def estimate(pair,project):
    # The second camera may crop the far corner. Both cameras must
    # resolve the long edges and a vertical corner between the lids.
    fields=[]
    for im in pair:
        g=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY)
        e=cv2.Canny(cv2.GaussianBlur(g,(5,5),.9),6,14)
        fields.append(cv2.distanceTransform(255-e,cv2.DIST_L2,3))
    def score(p):
        pts=corners(p)
        weights=np.linspace(.05,.95,17)[:,None]
        losses=[]
        for i,dt in enumerate(fields):
            a,b,c=pts[:,i:i+3].transpose(1,0,2)
            def edge(v,w,h,k):
                start=np.c_[v,np.full(len(p),h)]
                end=np.c_[w,np.full(len(p),k)]
                xyz=start[:,None,:]+weights*(end-start)[:,None,:]
                uv=project(xyz.reshape(-1,3))[i]
                x,y=np.rint(uv).astype(int).T
                dist=np.where((0<=x)&(x<1280)&(0<=y)&(y<720),dt[np.clip(y,0,719),np.clip(x,0,1279)],18.)
                return dist.reshape(len(p),-1).clip(0,18).mean(1)
            # Score both physical faces and the short exposed ends of
            # each lid. A line through the middle of a flat cap can snap
            # to either edge as the highlights change between requests.
            costs=[]
            for z in (.410,.258):
                costs.extend([edge(a,a,z,z-.020),edge(c,c,z,z-.020),
                              edge(b,c,z,z),edge(b,c,z-.020,z-.020),
                              edge(a,b,z-.020,z-.020)])
            losses.append(np.array(costs).T)
        return np.array(losses).transpose(1,0,2)
    def grid(x,y,a):
        return np.stack(np.meshgrid(x,y,a,indexing='ij'),axis=-1).reshape(-1,3)
    p=grid(np.arange(.365,.501,.01),np.arange(-.325,-.18,.01),np.deg2rad(np.arange(-47,-32,2)))
    for refine in [False,True]:
        costs=score(p)
        mean=costs.mean((1,2)) + 1.8 * abs(p[:,2]+.707)/.10
        j=np.argmin(mean)
        best=p[j]
        if not refine:
            x,y,a=best
            p=grid(x+np.arange(-.012,.013,.003),y+np.arange(-.012,.013,.003),
                   a+np.deg2rad(np.arange(-3,3.1,.75)))
    if costs[j].mean(1).max()>8.3 or np.max(costs[j,:,:5].mean(1))>9:
        raise ValueError('two aligned lids not visible')
    return best


def plan_boxes(pair,swap):
    """Align the two open fingers along the wall below the overhang."""
    from .controller import DOWN,trajectory
    views=[cv2.resize(im,(1280,720)) for im in pair]
    pose=estimate(views,project)
    xy=pose[:2]
    along=np.array([np.cos(pose[2]),np.sin(pose[2])])
    across=np.array([-along[1],along[0]])
    yaw=np.rad2deg(pose[2])+90.
    def turn(pitch):
        return Rotation.from_euler('ZY',[yaw,-pitch],degrees=True).as_matrix()@DOWN
    # Keep the palm behind the upper lid. The low, broad push places
    # both fingertips on the wall before advancing toward the free end.
    def point(u,v=0.):
        return xy+u*across+v*along
    stages=[
        ('align',point(-.209),.490,turn(12),0,56),
        ('descend',point(-.209),.301,turn(23),0,31),
        ('seat',point(-.158),.301,turn(23),0,18),
        ('slide',point(-.060,-.011),.300,turn(23),0,31),
        ('guide',point(.081,-.035),.291,turn(24),0,29),
        ('finish',point(.201,-.047),.286,turn(23),0,28),
        ('back',point(.107,-.045),.316,turn(23),0,19),
        ('withdraw',point(.091,-.045),.462,turn(0),0,28),
        ('settle',point(.091,-.045),.462,turn(0),0,45),
    ]
    return dict(swapped=swap,center=xy.tolist(),yaw=float(yaw)),trajectory(stages)
