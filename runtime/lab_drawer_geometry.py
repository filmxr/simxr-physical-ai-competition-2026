"""Estimate an open drawer's front handle from elongated highlights inside its dark front."""
import cv2
import numpy as np


def handles(rgb):
    gray=cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    # A handle is brighter than the drawer face above and below it.
    background=cv2.morphologyEx(gray,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(13,13)))
    mask=((gray.astype(float)-background>12)&(background<52)&(gray<226)).astype(np.uint8)
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,5),np.uint8))
    _,labels,stats,_=cv2.connectedComponentsWithStats(mask)
    candidates=[]
    for i,(_,_,w,h,area) in enumerate(stats[1:],1):
        if not (12<=w<=95 and 2<=h<=30 and 18<=area<=1000):continue
        y,x=np.where(labels==i);xy=np.column_stack((x,y))
        _,_,axes=np.linalg.svd(xy-xy.mean(axis=0),full_matrices=False)
        along,across=np.ptp((xy-xy.mean(axis=0))@axes.T,axis=0)
        if along<3.2*max(across,1) or abs(axes[0,1])>.55:continue
        center=xy.mean(axis=0)
        # Exclude distant background and shoulder-level gripper highlights.
        if not .25*gray.shape[0]<center[1]<.90*gray.shape[0]:continue
        candidates.append((center,axes[0],along))
    return candidates


def intersect_plane(pixel, image, camera, z):
    matrix=np.asarray(camera["camera_to_world"])
    h,w=image.shape[:2]
    focal=.5*h/np.tan(np.deg2rad(camera["vertical_fov_deg"]*.5))
    ray=matrix[:3,:3]@[(pixel[0]-(w-1)/2)/focal,(pixel[1]-(h-1)/2)/focal,1.]
    if abs(ray[2])<.015:
        return None
    scale=(z-matrix[2,3])/ray[2]
    return matrix[:3,3]+scale*ray if scale>0 else None


def drawer_front(images,cameras,reverse,middle=False):
    """Use the line of closed drawers to disambiguate the open handle."""
    from itertools import combinations
    proposals=[]
    for image,camera in zip(images[::-1] if reverse else images,cameras.values()):
        candidates=handles(image)
        for group in combinations(candidates,3):
            top,mid,bottom=sorted(group,key=lambda row:row[0][1])
            chosen=mid if middle else top
            still=top if middle else mid
            h,w=image.shape[:2]
            if abs(still[0][0]-bottom[0][0])>.035*w:
                continue
            if abs(chosen[0][0]-bottom[0][0])<.045*w or max(item[2] for item in group)>1.65*min(item[2] for item in group):
                continue
            if not (.045*h<mid[0][1]-top[0][1]<.23*h and .045*h<bottom[0][1]-mid[0][1]<.23*h):
                continue
            pixel,axis,length=chosen
            z=.951 if middle else 1.0764
            point=intersect_plane(pixel,image,camera,z)
            end=intersect_plane(pixel+axis*length/2,image,camera,z)
            below=intersect_plane(bottom[0],image,camera,.826)
            if below is None:
                continue
            if point is None or end is None:
                # The upper handle can be on the camera horizon. Recover its depth
                # from the bottom handle and the horizontal drawer slide instead.
                closed_end=intersect_plane(bottom[0]+bottom[1]*bottom[2]/2,image,camera,.826)
                if closed_end is None:continue
                tangent=closed_end[:2]-below[:2]
                tangent/=max(np.linalg.norm(tangent),1e-8)
                slide=np.array([-tangent[1],tangent[0]])
                matrix=np.asarray(camera["camera_to_world"])
                focal=.5*h/np.tan(np.deg2rad(camera["vertical_fov_deg"]*.5))
                ray=matrix[:3,:3]@[(pixel[0]-(w-1)/2)/focal,(pixel[1]-(h-1)/2)/focal,1.]
                scale,stroke=np.linalg.lstsq(np.c_[ray[:2],-slide],below[:2]-matrix[:2,3],rcond=None)[0]
                if scale<=0 or not .09<abs(stroke)<.35:continue
                point=matrix[:3,3]+scale*ray
                if abs(point[2]-z)>.075:continue
                end=point+np.r_[tangent,0.]
            delta=end[:2]-point[:2]
            outward=np.r_[-delta[1],delta[0],0.]
            outward/=max(1e-8,np.linalg.norm(outward))
            if np.dot(outward[:2],point[:2]-below[:2])<0:outward *= -1
            if not (.2<point[0]<.85 and -.46<point[1]<.46):continue
            score=abs(still[0][0]-bottom[0][0])+np.std([row[2] for row in group])
            proposals.append((score,point,outward))
    return min(proposals,key=lambda x:x[0])[1:] if proposals else None


def close_drawer(operator,cameras,reverse):
    front=drawer_front(operator.shoulder_images,cameras,reverse)
    if front is None:
        return {"phase":"open drawer front not localized"}
    point,outward=front
    lateral=np.array([outward[1],-outward[0],0.])
    rotation=operator.down_rotation(lateral)
    approach=point+.065*outward
    operator.grip=1.
    yield from operator.go(approach+[0,0,.13],rotation,tol=.012)
    depth=operator.site()[2,3]-operator.finger_bottom()
    approach[2]+=depth-.015
    if (yield from operator.go(approach,rotation,tol=.01))>.022:
        return {"phase":"drawer approach outside tolerance"}
    target=approach.copy()
    for _ in range(185):
        target-=.0017*outward
        yield from operator.step(target,rotation)
        # Once the handle stops moving, limit further pressure on the closed front.
        if np.dot(operator.site()[:3,3]-target,outward)>.027:break
    yield from operator.go(operator.site()[:3,3]+.06*outward,rotation)
    yield from operator.wait(22)
    return {"phase":"completed drawer push"}
