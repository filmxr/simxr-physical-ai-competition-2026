"""Stereo closed-box registration and a short-end approach for the Molmo table."""
import cv2
import numpy as np
from lab_remaining_vision import project, UP


def _distances(view):
    gray = cv2.cvtColor(view[0], cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 4, 12)
    return cv2.distanceTransform((edges == 0).astype('uint8'), cv2.DIST_L2, 3)


def _cost(poses, views, fields):
    # Project cap and seam, plus the outer walls between the two levels.
    # Sample all four sides even when perspective nearly merges two edges.
    x, y, angle = poses.T[:, :, None]
    c, s = np.cos(angle), np.sin(angle)
    u, v = np.array([[1,-1],[-1,-1],[-1,1],[1,1]]).T
    dx = .154*c*u - .200*s*v
    dy = .154*s*u + .200*c*v
    rings = np.stack((x+dx, y+dy, np.full_like(dx,1.055)), axis=2)
    mid = rings - .153*UP
    # The wall silhouette is inset from the lid. Start below the lip,
    # including a millimetre of allowance for antialiasing at both edges.
    wall = np.stack((x+.148*c*u-.194*s*v,y+.148*s*u+.194*c*v,
                     np.full_like(dx,1.037)),axis=2)
    f = np.linspace(.075,.925,10)[None,None,:,None]
    def lines(a,b):
        return a[:,:,None,:]*(1-f)+b[:,:,None,:]*f
    samples = np.concatenate((lines(rings,np.roll(rings,-1,axis=1)),
                              lines(mid,np.roll(mid,-1,axis=1)), lines(wall,wall-.135*UP),
                              lines(wall-.153*UP,wall-.288*UP)), axis=1)
    result = []
    for view,field in zip(views,fields):
        uv = project(view,samples.reshape(len(poses),-1,3))
        d = cv2.remap(field,uv.astype('f'),None,cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_CONSTANT,borderValue=12)
        d = d.clip(0,10).reshape(len(poses),4,4,10).mean(-1)
        result.append(np.sort(d,axis=2)[:,:,:3].mean(-1))
    return np.stack(result,axis=1)


def _grid(x, y, yaw):
    return np.stack(np.meshgrid(x,y,np.deg2rad(yaw)),axis=-1).reshape(-1,3)


def locate(views):
    fields = [_distances(view) for view in views]
    grid = _grid(np.arange(.401,.526,.01), np.arange(-.262,-.137,.01), np.arange(53,84,3))
    def rank(poses):
        costs = np.concatenate([_cost(chunk,views,fields)
                                for chunk in np.array_split(poses,1+len(poses)//240)])
        loss = (costs @ [.38,.31,.2,.11])
        return loss.mean(1)+.4*loss.max(1),costs
    scores,detail = rank(grid)
    i = scores.argmin()
    fine = grid[i]+_grid(np.arange(-.012,.013,.003),np.arange(-.012,.013,.003),np.arange(-4,5))
    losses,checks = rank(fine)
    j = losses.argmin()
    pose = fine[j]
    alt = (np.linalg.norm(grid[:,:2]-pose[:2],axis=1)>.036) | (abs(grid[:,2]-pose[2])>.19)
    return pose,checks[j],losses[j],scores[alt].min()


def _move(op, point, rotation, stride, tol=.0035, limit=48):
    # Bound orientation change as well as Cartesian steps. Asking IK for
    # the final yaw in one command can take a wide detour over the stack.
    for _ in range(limit):
        pose = op.site()
        delta = point - pose[:3,3]
        gap = np.linalg.norm(delta)
        turn = cv2.Rodrigues(rotation @ pose[:3,:3].T)[0]
        angle = np.linalg.norm(turn)
        if gap < tol and angle < .04:
            return
        if op.ik_fail_run >= 4:
            break
        R = cv2.Rodrigues(turn*min(1.,.115/max(angle,1e-8)))[0] @ pose[:3,:3]
        yield from op.step(pose[:3,3]+delta*min(1.,stride/max(gap,1e-8)), R)
    raise ValueError(f"side approach residual {gap:.4f} m, {angle:.4f} rad")


def _floor_lines(pose, views):
    """Two front edges and three posts per shoulder, below the moving box."""
    x,y,a = pose
    along = np.r_[np.sin(a),-np.cos(a),0.]
    across = np.r_[np.cos(a),np.sin(a),0.]
    corners = np.array([np.r_[x,y,.750] + .193*i*along + .147*j*across
                        for i,j in ((-1,-1),(-1,1),(1,1),(1,-1))])
    f = np.linspace(.09,.91,18)[None,:,None]
    points = []
    for view,(i,j,k) in zip(views,[(0,1,2),(1,0,3)],strict=True):
        foot = corners[[i,j],None,:]*(1-f)+corners[[j,k],None,:]*f
        posts = corners[[i,j,k],None,:]+f*.135*UP
        points.append(project(view,np.vstack([foot,posts])).astype('f'))
    return points


def _visible(views, fields, lines, site, entering):
    # Allow small translations of the supporting box during contact.
    # Require the same shift to explain the footprint and the wall posts.
    offsets = [-2,0,2] if entering else np.arange(-24,25,4)
    shifts = np.stack(np.meshgrid(offsets,offsets),axis=-1).astype('f').reshape(-1,1,2)
    for side,(view,field,points) in enumerate(zip(views,fields,lines,strict=True)):
        uv = points.reshape(1,-1,2)+shifts
        d = cv2.remap(field,uv,None,cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_CONSTANT,borderValue=12)
        edge = (d<6).reshape(-1,5,18).mean(-1)
        if not np.any((edge.mean(1)>(.83 if entering else .56)) &
                      (edge[:,:2].max(1)>.62) & (edge[:,2:].max(1)>.62)):
            raise ValueError(f"lost lower box on shoulder {side}")
        # A camera reset can leave both the wall and the lower box intact.
        u,v = np.rint(project(view,site[:3,3]-.042*site[:3,2])).astype(int)
        hand = view[0][max(0,v-22):v+22,max(0,u-22):u+22]
        if hand.size<24*24*3 or (hand.max(2)<57).mean()<.045:
            raise ValueError(f"hand projection missing on shoulder {side}")


def _stroke(op,pose):
    x,y,yaw = pose
    # Approach the short end that faces the base. Moving down the long
    # axis keeps the wrist away from the second shoulder's wall strip.
    n = np.r_[np.sin(yaw),-np.cos(yaw),0.]
    def rotation(lean):
        return np.column_stack((n*np.cos(lean)+UP*np.sin(lean),np.cross(n,UP),
                                n*np.sin(lean)-UP*np.cos(lean)))
    def move(u,z,lean,stride=.020,**kw):
        return _move(op,np.r_[x,y,z]+u*n,rotation(lean),stride,**kw)
    # Span the end face with both pads. Roll the trailing edge up around
    # the supported far edge, then back off and let it settle.
    yield from move(-.232,1.113,.36)
    yield from move(-.232,.981,.36)
    yield from move(-.211,.981,.36,.006,tol=.002)
    yield from move(-.167,1.085,.36,.008,tol=.005)
    yield from move(-.240,1.098,.19,.014)
    # Reduce lean while tucked near the base to keep elbow flexion in
    # range. Re-establish lean as both pads drive just above the lower lid.
    yield from move(-.232,.939,.19)
    yield from move(-.198,.939,.26,.009)
    yield from move(-.130,.939,.35,.013)
    yield from move(.236,.939,.35,.014,limit=72)
    yield from move(.150,.977,.35,.015)
    yield from move(.150,1.113,.35)
    yield from op.wait(24,rotation(.35))


def unstack(op,cal,reverse):
    try:
        # The parent checks the prompt, room and order on each observation.
        if (abs(op.measured_grip)>.04 or
                np.max(abs(op.q-[-.029,-.267,-.052,-1.645,-.054,1.579,.089]))>.05 or
                op.wrist_image.std()<12):
            raise ValueError("unconfirmed open home")
        def current():
            images = op.shoulder_images[::-1] if reverse else op.shoulder_images
            return list(zip(images,cal.values(),strict=True))
        views = current()
        pose,cost,loss,other = locate(views)
        x,y,yaw = pose
        if (loss>2.65 or other-loss<.13 or np.any(cost>[3.4,2.4,2.6,3.8])
                or not (.410<x<.512 and -.25<y<-.15 and 1.<yaw<1.43)):
            raise ValueError("ambiguous closed stack")
        origin = op.site()[:3,3].copy()
        lines = _floor_lines(pose,views)
        patches = [im[34:99,300:379].copy() for im,_ in views]
        _visible(views,[_distances(v) for v in views],lines,op.site(),True)
        print('Stack fit',pose.round(5),cost.astype(float).round(2).tolist(),round(loss,3),round(other,3),flush=True)
        departed = False
        for action in _stroke(op,pose):
            yield action
            views = current()
            fields = [_distances(v) for v in views]
            site = op.site()
            _visible(views,fields,lines,site,False)
            distance = np.linalg.norm(site[:3,3]-origin)
            if distance>.10:
                departed = True
            if departed:
                if distance<.05 or any(cv2.matchTemplate(
                        im[30:103,296:383],patch,cv2.TM_CCOEFF_NORMED).max()>.92
                        for (im,_),patch in zip(views,patches,strict=True)):
                    raise ValueError("unexpected home view")
            elif np.any(_cost(pose[None,:],views,fields)[0,:,:2]>[3.4,2.4]):
                raise ValueError("changed stack before approach")
        return {"phase":"released"}
    except (ValueError, ArithmeticError, np.linalg.LinAlgError, cv2.error) as error:
        op.request_flux = True
        return {"phase":str(error)}
