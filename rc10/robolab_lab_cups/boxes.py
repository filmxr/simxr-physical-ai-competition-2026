"""Fit two rectangular lids to calibrated edge maps and push the upper bin."""
import cv2
import numpy as np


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


def unstack(builder,turn,pose):
    # Contact the lower portion of the upper wall, well below its lid.
    # Approach from the side of the table with free space across from it.
    xy=pose[:2]
    axis=np.array([np.cos(pose[2]),np.sin(pose[2])])
    across=np.array([-axis[1],axis[0]])
    start=xy-.211*across
    end=xy+.182*across
    builder.go('align',np.r_[start,.592],turn,1,63)
    builder.go('descend',np.r_[start,.451],turn,1,27)
    builder.hold('seat',1,5)
    # Ease the rear wall over the lower lid before withdrawing. Limit
    # travel to leave the center of the released box over the worktop.
    builder.go('slide',np.r_[xy-.024*across,.451],turn,1,44)
    builder.go('edge',np.r_[xy+.062*across,.451],turn,1,31)
    builder.go('finish',np.r_[end,.451],turn,1,32)
    builder.go('clear',np.r_[end,.566],turn,1,23)
    builder.hold('release',0,10)
    return builder.steps
