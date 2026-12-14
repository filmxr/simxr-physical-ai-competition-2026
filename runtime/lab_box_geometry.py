"""Fit the top and middle rim of stacked transparent boxes in calibrated views."""
import cv2
import numpy as np
from lab_skills import project
from lab_skills_extra import hypotheses


def rim_fit(images,cameras,reverse,near=None,lift=0.):
    raw=images[::-1] if reverse else images
    views=[]
    for image,camera in zip(raw,cameras.values()):
        image=cv2.resize(image,(320,180),interpolation=cv2.INTER_AREA)
        gray=cv2.cvtColor(image,cv2.COLOR_RGB2GRAY)
        edges=cv2.Canny(cv2.GaussianBlur(gray,(3,3),0),6,17)
        distance=cv2.distanceTransform((edges==0).astype("uint8"),cv2.DIST_L2,3)
        views.append((image,distance,camera))
    def score(poses,height,half,mid=True):
        corners=np.array([[-1,-1],[1,-1],[1,1],[-1,1]])*half
        xy=(corners[:,None]+(np.roll(corners,-1,axis=0)-corners)[:,None]*np.linspace(.08,.92,9)[None,:,None]).reshape(-1,2)
        ca=np.cos(poses[:,2,None]);sa=np.sin(poses[:,2,None])
        x=poses[:,0,None]+ca*xy[:,0]-sa*xy[:,1];y=poses[:,1,None]+sa*xy[:,0]+ca*xy[:,1]
        loss=0.
        for image,dt,camera in views:
            for z,weight in ([(height,1.),(.75+(height-.75)/2,.5)] if mid else [(height,1.)]):
                pts=np.stack([x,y,np.full_like(x,z)],axis=-1)
                uv=np.rint(project(pts.reshape(-1,3),image,camera)).astype(int)
                ix,iy=uv.T; valid=(ix>=0)&(ix<320)&(iy>=0)&(iy<180)
                diff=np.where(valid,dt[iy.clip(0,179),ix.clip(0,319)],9.).clip(0,9).reshape(len(x),4,-1)
                # All four sides contribute. Slight occlusion on one edge is possible.
                loss+=weight*np.sort(diff.mean(-1),axis=1)[:,:3].mean(1)
        return loss
    if near is None:
        candidates=hypotheses(np.arange(.32,.68,.035),np.arange(-.33,.31,.04),np.deg2rad(np.arange(-85,91,15)))
        sizes=[np.array([.094,.144]),np.array([.12,.16]),np.array([.15,.20])]
        heights=np.arange(.970,1.076,.025)
    else:
        pos,z,half=near;sizes=[half];heights=[z+lift]
        candidates=hypotheses(pos[0]+np.arange(-.035,.036,.01),pos[1]+np.arange(-.035,.036,.01),pos[2]+np.deg2rad(np.arange(-9,10,3)))
    fits=[]
    for half in sizes:
        for h in heights:
            losses=np.concatenate([score(a,h,half,near is None) for a in np.array_split(candidates,max(1,len(candidates)//300))])
            i=np.argmin(losses); fits.append((losses[i],candidates[i],h,half))
    _,best,z,size=min(fits,key=lambda v:v[0])
    candidates=hypotheses(best[0]+np.arange(-.023,.024,.004),best[1]+np.arange(-.023,.024,.004),best[2]+np.deg2rad(np.arange(-9,10,2)))
    fits=[]
    for h in z+np.arange(-.009,.01,.0045):
        losses=score(candidates,h,size,near is None)
        i=np.argmin(losses);fits.append((losses[i],candidates[i],h,size))
    loss,pos,z,size=min(fits,key=lambda v:v[0])
    if loss>(3.6 if near is None else 2.8):return None
    return pos,z,size


def unstack(op,cal,reverse):
    yield from op.wait(10)
    fitted=rim_fit(op.shoulder_images,cal,reverse)
    if fitted is None:return {"phase":"stack rim lacks two-camera support"}
    fitted=refine_extent(fitted,op.shoulder_images,cal,reverse)
    upper,z,half=fitted
    axis=np.r_[np.cos(upper[2]),np.sin(upper[2]),0.]
    side=np.r_[-axis[1],axis[0],0.]
    if np.dot(upper[:2],axis[:2])<0:axis=-axis
    rotation=op.down_rotation(axis)
    tip=np.r_[upper[:2],z-.021]-(half[0]-.002)*axis
    yield from op.go(tip+[0,0,.12],rotation)
    pick=tip+[0,0,op.site()[2,3]-op.finger_bottom()]
    if (yield from op.go(pick,rotation,tol=.005))>.016:return {"phase":"near rim unreachable"}
    op.grip=1.;yield from op.wait(18,rotation)
    origin=op.site()[:3,3].copy()
    yield from op.go(pick+[0,0,.105],rotation,tol=.006)
    rise=op.site()[2,3]-origin[2]
    held=rim_fit(op.shoulder_images,cal,reverse,near=fitted,lift=rise)
    if rise<.060 or held is None:return {"phase":"lift unconfirmed"}
    destinations=[upper[:2]+sign*(2*extent+.035)*basis[:2]
                  for basis,extent in zip((axis,side),half) for sign in (-1,1)]
    reachable=[point for point in destinations
               if .22<point[0]<.80 and abs(point[1])<.46 and np.linalg.norm(point)<.82]
    if not reachable:return {"phase":"no supported release position"}
    dest=min(reachable,key=np.linalg.norm)
    carry=op.site()[:3,3]+np.r_[dest-held[0][:2],0.]
    yield from op.go(carry,rotation,tol=.006)
    yield from op.go(carry-[0,0,rise+(z-.750)/2-.005],rotation,tol=.006)
    op.grip=0.;yield from op.wait(15,rotation)
    yield from op.go(op.site()[:3,3]+[0,0,.12],rotation)
    yield from op.wait(24,rotation)
    return {"phase":"released"}


def refine_extent(fit,images,cameras,reverse):
    """Use complete horizontal rim spans to resolve ambiguous short edge fits."""
    from scipy.optimize import least_squares
    xy,z,size=fit
    obs=[]
    signs=np.array([[-1,-1],[1,-1],[1,1],[-1,1]])
    def corners(params):
        x,y,yaw,h,a,b=params
        c,s=np.cos(yaw),np.sin(yaw)
        return np.c_[(signs*[a,b])@np.array([[c,s],[-s,c]])+[x,y],np.full(4,h)]
    seed=np.r_[xy,z,size]
    for img,camera in zip(images[::-1] if reverse else images,cameras.values()):
        rgb=cv2.resize(img,(480,270),interpolation=cv2.INTER_AREA)
        shape=project(corners(seed),rgb,camera)
        center=shape.mean(0);w=max(np.ptp(shape[:,0]),30.)
        g=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
        edges=cv2.Canny(cv2.GaussianBlur(g,(3,3),0),6,18)
        lines=cv2.HoughLinesP(edges,1,np.pi/180,threshold=10,minLineLength=11,maxLineGap=5)
        accepted=[]
        for x,y,a,b in lines.reshape(-1,4) if lines is not None else ():
            if abs(a-x)<2 or abs((b-y)/(a-x))>.26:continue
            if abs((a+x)/2-center[0])>w or abs((b+y)/2-center[1])>9:continue
            accepted.extend([[x,y],[a,b]])
        if len(accepted)<4:return fit
        points=np.array(accepted)
        anchors=np.array([points[:,0].min(),points[:,0].max(),np.median(points[:,1])])
        obs.append((rgb,camera,anchors))
    def residual(p):
        values=[]
        for rgb,camera,(left,right,height) in obs:
            uv=project(corners(p),rgb,camera)
            values.extend((uv[:,0].min()-left,min(uv[:,0].max(),479.)-right,uv[:,1].mean()-height))
        values.extend((2*np.sin(p[2]-seed[2]),10*(p[4]-size[0]),10*(p[5]-size[1])))
        return values
    best=least_squares(residual,seed,bounds=([.16,-.44,-np.pi,.90,.075,.09],[.85,.44,np.pi,1.14,.24,.31]),max_nfev=75)
    if np.max(np.abs(best.fun[:6]))>5.:return fit
    return best.x[:3],best.x[3],best.x[4:6]
