"""Triangulate the upper blue cup silhouette observed by both shoulders."""
import cv2
import numpy as np
from lab_skills import project
from lab_camera_policy import COLOR_RANGES


def locate_rim(views,cameras,seed):
    lines=[]
    for name,camera in cameras.items():
        rgb=views[name]
        hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
        lo,hi=COLOR_RANGES["blue"][0]
        mask=cv2.inRange(hsv,(lo,75,38),(hi,255,255))
        contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        h,w=rgb.shape[:2]
        predicted=project(np.r_[seed,.803][None,:],rgb,camera)[0]
        choices=[]
        for contour in contours:
            x,y,width,height=cv2.boundingRect(contour)
            if cv2.contourArea(contour)<14 or min(width,height)<4:continue
            center=np.array([x+(width-1)/2,y+(height-1)/2])
            distance=np.linalg.norm(center-predicted)
            if distance>max(.04*w,width):continue
            # At the two side extrema the projected circular rim is near its centre height.
            rows,cols=np.where(mask[y:y+height,x:x+width]!=0)
            top=[]
            for col in range(width):
                occupied=rows[cols==col]
                if len(occupied):top.append([col,occupied.min()])
            top=np.array(top)
            if len(top)<4:continue
            side=top[np.abs(top[:,0]-(width-1)/2)>.28*width,1]
            point=np.array([center[0],y+np.percentile(side,65)])
            choices.append((distance,point))
        if not choices:return None,{"reason":"cup silhouette unavailable"}
        _,point=min(choices,key=lambda v:v[0])
        pose=np.array(camera["camera_to_world"])
        f=.5*h/np.tan(np.deg2rad(camera["vertical_fov_deg"]/2))
        ray=pose[:3,:3]@[(point[0]-(w-1)/2)/f,(point[1]-(h-1)/2)/f,1.]
        lines.append((pose[:3,3],ray))
    (a,u),(b,v)=lines
    t=np.linalg.lstsq(np.c_[u,-v],b-a,rcond=None)[0]
    pa,pb=a+t[0]*u,b+t[1]*v
    gap=np.linalg.norm(pa-pb)
    rim=(pa+pb)/2
    metrics={"gap_m":float(gap),"height_m":float(rim[2])}
    if min(t)<=0 or gap>.025 or not .785<rim[2]<.9 or np.linalg.norm(rim[:2]-seed)>.035:
        return None,metrics
    return rim[:2],metrics


def handle_axis(center,frames,cameras):
    """Estimate a tabletop handle axis and disambiguate its blade end by contrast."""
    angles=np.deg2rad(np.arange(0,360,3))
    directions=np.c_[np.cos(angles),np.sin(angles)]
    normals=directions[:,::-1]*[-1,1]
    def samples(image,camera,distances,lateral,z):
        xy=center[:2]+directions[:,None]*np.asarray(distances)[None,:,None]+lateral*normals[:,None]
        points=np.c_[xy.reshape(-1,2),np.full(xy.size//2,z)]
        pixels=np.rint(project(points,image,camera)).astype(int)
        h,w=image.shape[:2];x,y=pixels.T
        return image[y.clip(0,h-1),x.clip(0,w-1)].reshape(len(angles),-1,3).astype(float)
    alignment=np.zeros(len(angles));ends=np.zeros(len(angles))
    for k,c in cameras.items():
        rgb=frames[k]
        red=samples(rgb,c,np.linspace(-.036,.036,13),0.,center[2])
        alignment+=np.maximum(0,red[:,:,0]-red[:,:,1:].max(2)).mean(1)
        for side in (-.020,.020):
            blade=samples(rgb,c,np.linspace(.062,.134,12),0.,.757)
            backdrop=samples(rgb,c,np.linspace(.062,.134,12),side,.757)
            ends+=np.linalg.norm(blade-backdrop,axis=2).clip(0,140).mean(1)
    i=np.argmax(alignment+.22*ends)
    return np.r_[directions[i],0.]


def transfer_azimuth(op,rotation,rim,tip_in_tool,*,unreachable=0):
    """Choose a reachable azimuth for the same downward utensil placement."""
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation
    from pose_ik import tool_kinematics,self_collision_clearances
    from policy import LOWER,UPPER
    candidates=[]
    base_inv=np.linalg.inv(op.base)
    for degrees in (0,-60,60,-120,120,180):
        turn=Rotation.from_euler("z",degrees,degrees=True).as_matrix()@rotation
        above=rim+[0,0,.052]-turn@tip_in_tool
        goal=np.eye(4);goal[:3,:3]=turn;goal[:3,3]=above
        goal=base_inv@goal
        def residual(q):
            pose=tool_kinematics(q,op.tool)[0]
            orient=Rotation.from_matrix(goal[:3,:3]@pose[:3,:3].T).as_rotvec()
            return np.r_[pose[:3,3]-goal[:3,3],.22*orient,.003*(q-op.q)]
        sol=least_squares(residual,np.clip(op.q,LOWER+.012,UPPER-.012),bounds=(LOWER+.010,UPPER-.010),max_nfev=45)
        error=np.linalg.norm(residual(sol.x)[:6])
        clearance=float(np.min(self_collision_clearances(sol.x)[0]))
        if error<.009 and clearance>.008:
            candidates.append((error+.00004*abs(degrees),degrees))
    return min(candidates)[1] if candidates else unreachable


def flip_path(op, destination, rotation):
    """Check connected wrist poses with the same bounded IK used by step()."""
    from scipy.spatial.transform import Rotation
    from pose_ik import joint_targets, panda_flange
    from policy import LOWER, UPPER

    high = op.site()[:3, 3].copy()
    base_inv = np.linalg.inv(op.base)
    # IK only models arm self-collision. Keep the flange above the bench
    # even when the inverted tool points upward. Yaw preserves this height.
    flange_offset = (rotation @ np.linalg.inv(op.tool)[:3, 3])[2]
    destination = destination.copy()
    # Reserve 60 mm above the bench plus 4 mm of tracking margin.
    raise_by = max(0., .750 + .060 + .004 - flange_offset - destination[2])
    if raise_by > .020:
        return None
    destination[2] += raise_by
    for yaw in (0, -30, 30, -60, 60, -90, 90, -120, 120, 180):
        for dx, dy in ((0., 0.), (-.055, .065), (.055, .045), (0., -.065)):
            landing = destination + [dx, dy, 0.]
            above = landing.copy()
            above[2] = high[2]
            turn = Rotation.from_euler("z", yaw, degrees=True).as_matrix() @ rotation
            path = [(high + f * (above - high),
                     Rotation.from_euler("z", yaw*f, degrees=True).as_matrix() @ rotation)
                    for f in np.linspace(0., 1., max(3, abs(yaw)//15) + 1)[1:]]
            path.extend((point, turn) for point in np.linspace(above, landing, 9)[1:])
            q = op.q.copy()
            for point, orient in path:
                goal = np.eye(4)
                goal[:3, 3], goal[:3, :3] = point, orient
                q = joint_targets(base_inv @ goal, q, op.tool, LOWER, UPPER)
                if not np.all(np.isfinite(q)):
                    break
                flange = op.base @ panda_flange(q)
                if flange[2, 3] < .810:
                    break
                pose = flange @ op.tool
                if (np.linalg.norm(pose[:3, 3] - point) > .009 or
                        np.linalg.norm(pose[:3, :3] - orient) > .12):
                    break
            else:
                return above, landing, yaw, turn


def recover_flip(op, destination, rotation, relative_up):
    """Reorient at clearance, then track the inverted cup through descent."""
    from scipy.spatial.transform import Rotation

    plan = flip_path(op, destination, rotation)
    if plan is None:
        return np.inf
    above, landing, yaw, turn = plan
    high = op.site()[:3, 3].copy()
    # go() skips rotation-only targets. Use small steps and check actual tracking.
    for f in np.linspace(0., 1., max(12, abs(yaw)//3) + 1)[1:]:
        rot = Rotation.from_euler("z", yaw*f, degrees=True).as_matrix() @ rotation
        yield from op.step(high + f*(above-high), rot)
        if op.ik_fail_run >= 8 or op.done:
            return np.inf
    yield from op.wait(6, turn)
    tool_to_flange = np.linalg.inv(op.tool)
    for target in np.linspace(above, landing, 9):
        error = yield from op.go(target, turn, tol=.005, limit=32)
        site = op.site()
        if (error > .012 or (site[:3, :3] @ relative_up)[2] > -.92
                or (site @ tool_to_flange)[2, 3] < .810):
            return np.inf
    return error
