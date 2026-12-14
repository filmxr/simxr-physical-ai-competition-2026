"""Fit a tapered basket to both dark exterior silhouettes."""
import cv2
import numpy as np
from scipy.optimize import least_squares
from lab_skills import project

SIGNS=np.array([[-1,-1],[-1,1],[1,-1],[1,1]])
ANGLES=np.arange(0,2*np.pi,np.pi/12)
DIRECTIONS=np.column_stack((np.cos(ANGLES),np.sin(ANGLES)))


def observed_hull(image):
    gray=cv2.cvtColor(image,cv2.COLOR_RGB2GRAY)
    h,w=gray.shape
    contours,_=cv2.findContours((gray<57).astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    possible=[]
    for contour in contours:
        x,y,width,height=cv2.boundingRect(contour)
        area=cv2.contourArea(contour)
        if not (.025*w*h<area<.25*w*h and .13*w<width<.70*w and y>.20*h and y+height<.98*h):continue
        hull=cv2.convexHull(contour).reshape(-1,2).astype(float)
        if area>.83*cv2.contourArea(hull.astype('float32')):
            possible.append((area,hull))
    return max(possible,key=lambda row:row[0])[1] if possible else None


def fit_transfer_basket(obs,cal,log):
    from lab_sprint_basket import Stop
    pairs=[]
    for name,camera in cal.items():
        rgb=obs[name]
        hull=observed_hull(rgb)
        if hull is None:raise Stop("basket silhouette not isolated")
        pairs.append((rgb,camera,(hull@DIRECTIONS.T).max(0),hull))
    def error(params):
        x,y,angle,hx,hy,height,taper_x,taper_y=params
        c,s=np.cos(angle),np.sin(angle)
        rot=np.array([[c,s],[-s,c]])
        xy=np.vstack([SIGNS*[hx,hy],SIGNS*[hx*taper_x,hy*taper_y]])@rot+[x,y]
        vertices=np.c_[xy,np.repeat([height,.750],4)]
        return np.concatenate([((project(vertices,rgb,cam)@DIRECTIONS.T).max(0)-obs)/rgb.shape[1]*640
                               for rgb,cam,obs,_ in pairs])
    bounds=([.23,-.40,-np.pi,.07,.095,.85,.58,.58],[.78,.40,np.pi,.30,.34,1.11,1.01,1.01])
    trials=[least_squares(error,[.48,0,angle,.115,.15,.915,.78,.78],bounds=bounds,max_nfev=65) for angle in (-1.0,0.,1.0)]
    best=min(trials,key=lambda t:t.cost)
    loss=np.sqrt(np.mean(best.fun**2))
    if loss>4.5:raise Stop("basket outline fit disagrees between cameras")
    refs=[]
    for _,_,_,hull in pairs:
        edge=[]
        for a,b in zip(hull,np.roll(hull,-1,axis=0)):
            edge.extend(np.linspace(a,b,max(2,int(np.linalg.norm(a-b)/3)),endpoint=False))
        edge=np.asarray(edge);middle=hull.mean(0)
        refs.append((edge,middle+.83*(edge-middle)))
    log.update(fitted_half_extents=best.x[3:5].tolist(), fitted_rim_z=float(best.x[5]),fitted_floor_half_extents=(best.x[3:5]*best.x[6:8]).tolist(),outline_error_px=float(loss))
    return best.x[:3],refs
