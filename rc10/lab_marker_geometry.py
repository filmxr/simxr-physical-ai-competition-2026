"""Estimate a marker from collinear dark barrel segments on the calibrated table."""
import numpy as np
from lab_camera_policy import stereo_point
from lab_sprint_marker_bowl import fit, segment

TABLE=.750


def barrel(frames, cameras, allow_cropped=False):
    candidates=[]
    for rgb,camera in zip(frames.values(),cameras.values()):
        segments=segment(rgb,camera,TABLE+.004,((.295,.73),(-.38,.40)),min_length=.032)
        # A long smear across two disconnected barrel sections in a
        # compressed view must not displace a shorter stereo fit.
        if not allow_cropped:
            segments = [s for s in segments if 2*np.linalg.norm(s[1]-s[2]) <= .160]
        view=[]
        for _,center,rear in segments:
            axis=center-rear
            half=np.linalg.norm(axis)
            axis=axis/half
            endpoints=[rear,center+half*axis]
            for _,other,tail in segments:
                v=other-tail
                dist=other-center
                if abs(axis@v)<.88*np.linalg.norm(v) or abs(axis[0]*dist[1]-axis[1]*dist[0])>.012 or np.linalg.norm(dist)>.115:
                    continue
                endpoints.extend((tail,other+v))
            along=(np.array(endpoints)-center)@axis
            length=np.ptp(along)
            if .055<length<.19:
                view.append((center+axis*(along.max()+along.min())/2,axis,length))
        candidates.append(view)
    votes=[]
    for a,u,h in candidates[0]:
        for b,v,j in candidates[1]:
            gap=np.linalg.norm(a-b)
            if gap>.048 or abs(u@v)<.70:continue
            votes.append((gap+abs(.135-h)*.2+abs(.135-j)*.2,(a+b)/2,u if h>j else v))
    if votes:return min(votes,key=lambda row:row[0])[1:]
    if allow_cropped:
        from lab_skills import project
        visible=[]
        keys=tuple(cameras)
        for i,view in enumerate(candidates):
            far=keys[1-i]
            h,w=frames[far].shape[:2]
            for center,axis,length in view:
                x,y=project(np.r_[center,TABLE+.004][None,:],frames[far],cameras[far])[0]
                if not (.04*w<x<.96*w and .04*h<y<.94*h) and .09<length<.17:
                    visible.append((abs(length-.135),center,axis))
        if visible:return min(visible,key=lambda row:row[0])[1:]
    return None


def _support_height(op, center, rotation, depth):
    """Measure the open-pad stop while straddling a stereo-localized barrel."""
    if (yield from op.go(np.r_[center, TABLE + depth + .025], rotation,
                         tol=.008, limit=45)) > .008:
        return None
    samples = []
    for _ in range(22):
        pose = op.site()
        if (op.ik_fail_run or op.measured_grip > .045 or pose[2, 2] > -.998
                or np.linalg.norm(pose[:2, 3] - center) > .005):
            return None
        pad = op.finger_bottom()
        samples.append(pad)
        # Bound the descent to 4 mm per observation. Do not infer a new
        # plane from a single miss, a tilted hand, or an arbitrary obstruction.
        if len(samples) >= 3 and np.ptp(samples[-3:]) < .00035:
            stop = float(np.median(samples[-3:]))
            if abs(stop - TABLE) <= .0025:
                return TABLE
            # Repeated open-pad stops in the measured lab arm frame
            # were 15 mm above the nominal table used for rectification.
            if abs(stop - (TABLE + .015)) <= .002 and samples[0] - stop > .004:
                return stop
            return None
        target_z = max(TABLE + depth, pose[2, 3] - .004)
        yield from op.step(np.r_[center, target_z], rotation)
    return None


def carry_marker(op,cameras,reverse,route):
    names=tuple(cameras)
    def frames():
        images=op.shoulder_images
        return dict(zip(names,images[::-1] if reverse else images))
    start=barrel(frames(),cameras,allow_cropped=route=="marker")
    if start is None:return {"phase":"marker lacks agreement across views"}
    center,axis=start
    if route=="marker":
        goal=center+np.array([.125,0.])
    else:
        receiver=stereo_point(op.last_obs if not reverse else dict(zip(names,[op.last_obs[k] for k in names[::-1]])),cameras,"red",z_min=.748,z_max=.85)
        if receiver is None:return {"phase":"red receiver unavailable"}
        goal=receiver["xyz"][:2].copy()
        if route=="marker_bowl":
            # The visible red wall can pull the stereo centroid off the opening.
            rim=fit(op,cameras,reverse,height=TABLE+.058,near=goal,radius=.075)
            if rim is not None:
                goal=rim
    if route=="marker_beside":
        direction=center-goal
        if np.linalg.norm(direction)<.001:return {"phase":"receiver overlaps marker"}
        goal+=.115*direction/np.linalg.norm(direction)
    rotation=op.down_rotation(np.r_[-axis[1],axis[0],0.])
    if (yield from op.go(np.r_[center,TABLE+.17],rotation,tol=.005))>.016:return {"phase":"hover unreachable"}
    depth=op.site()[2,3]-op.finger_bottom()
    support = TABLE
    if route in {"marker_beside", "marker_bowl"}:
        support = yield from _support_height(op, center, rotation, depth)
        if support is None:
            return {"phase": "marker support unconfirmed"}
    pick=np.r_[center,support+depth+.0018]
    if (yield from op.go(pick,rotation,tol=.0025,limit=145))>.008:
        return {"phase":"marker descent outside tolerance"}
    if route == "marker_beside":
        return (yield from _transfer(op, center, rotation, support, goal))
    if route == "marker_bowl":
        return (yield from _insert(op, center, axis, rotation, support, goal))
    for i in range(32):
        site=op.site()[:3,3].copy()
        gap=op.finger_bottom()-support
        if gap<-.003 or gap>.011:return {"phase":"marker fingertip depth outside range","gap":float(gap)}
        op.grip=min(1.,(i+1)/15)
        corrected=np.r_[center,site[2]+np.clip(.0013-gap,-.0017,.0017)]
        yield from op.step(corrected,rotation)
    yield from op.wait(6,rotation)
    origin=op.site()[:3,3].copy()
    yield from op.go(origin+[0,0,.13],rotation)
    if (yield from op.go(np.r_[goal,origin[2]+.13],rotation,tol=.006))>.015:return {"phase":"carry unreachable"}
    yield from op.go(np.r_[goal,origin[2]+.005],rotation)
    op.grip=0.
    yield from op.wait(18,rotation)
    yield from op.go(op.site()[:3,3]+[0,0,.09],rotation)
    yield from op.wait(20,rotation)
    return {"phase":"released"}


def _transfer(op, center, rotation, support, goal):
    from lab_carry import ease, trajectory, travel

    # Keep the gradual, depth-compensated pinch. The old 23 extra full-
    # pressure observations let the wrist creep up before the actual lift.
    for i in range(18):
        pose = op.site()
        gap = op.finger_bottom() - support
        if (not -.003 <= gap <= .011 or op.ik_fail_run or pose[2, 2] > -.998
                or np.linalg.norm(pose[:2, 3] - center) > .007):
            return {"phase": "marker pinch pose lost"}
        op.grip = min(1., (i+1)/15)
        corrected = np.r_[center, pose[2, 3] + np.clip(.0013-gap, -.0017, .0017)]
        yield from op.step(corrected, rotation)

    pinch = op.measured_grip
    start = op.site()
    origin = start[:3, 3]
    if (not .53 < pinch < .965 or op.ik_fail_run
            or not -.003 < op.finger_bottom()-support < .011
            or np.linalg.norm(origin[:2]-center) > .007):
        return {"phase": "marker grasp unconfirmed"}

    # The replayed gripper slipped during the vertical lift or soon after.
    # Lift while crossing the clear tabletop in a single paced reply.
    end = origin[2] + .014
    path = []
    for i, t in enumerate(travel(31, 6)):
        xy = origin[:2] + t*(goal-origin[:2])
        rise = .052*ease(i/7)
        rise -= .038*ease((i-24)/6)
        path.append((np.r_[xy, origin[2]+rise], rotation))
    batch = trajectory(op, path + [path[-1]])
    if batch is None:
        return {"phase": "marker transfer unreachable"}
    yield batch

    def retained():
        return (abs(op.measured_grip-pinch) < .055 and not op.ik_fail_run
                and np.linalg.norm(op.site()[:2, 3] - goal) < .025)
    if not retained():
        return {"phase": "marker lost in transit"}
    if (yield from op.go(np.r_[goal, end], rotation, tol=.005, limit=10)) > .009 or not retained():
        return {"phase": "marker arrival unconfirmed"}

    target = np.r_[goal, origin[2]+.005]

    if (not retained() or (yield from op.go(target, rotation, tol=.004, limit=12)) > .010
            or not retained() or np.linalg.norm(op.site()[:3, :3]-rotation) > .08):
        return {"phase": "marker release pose unconfirmed"}
    op.grip = 0.
    yield from op.wait(18, rotation)
    if op.measured_grip > .08:
        return {"phase": "marker opening unconfirmed"}
    yield from op.go(op.site()[:3, 3]+[0, 0, .09], rotation)
    yield from op.wait(20, rotation)
    return {"phase": "released"}


def _insert(op, center, axis, rotation, support, goal):
    from lab_carry import ease, trajectory, travel
    from scipy.spatial.transform import Rotation

    # Keep the gradual, depth-compensated pinch. The old 23 extra full-
    # pressure observations let the wrist creep up before the actual lift.
    for i in range(18):
        pose = op.site()
        gap = op.finger_bottom() - support
        if (not -.003 <= gap <= .011 or op.ik_fail_run or pose[2, 2] > -.998
                or np.linalg.norm(pose[:2, 3] - center) > .007):
            return {"phase": "marker pinch pose lost"}
        op.grip = min(1., (i+1)/15)
        corrected = np.r_[center, pose[2, 3] + np.clip(.0013-gap, -.0017, .0017)]
        yield from op.step(corrected, rotation)

    pinch = op.measured_grip
    start = op.site()
    origin = start[:3, 3]
    if (not .53 < pinch < .965 or op.ik_fail_run
            or not -.003 < op.finger_bottom()-support < .011
            or np.linalg.norm(origin[:2]-center) > .007):
        return {"phase": "marker grasp unconfirmed"}

    # Low acceleration on takeoff and arrival. Keep the successful transfer.
    path = [(np.r_[origin[:2]+t*(goal-origin[:2]), origin[2]+.125*ease(i/12)], rotation)
            for i, t in enumerate(travel(31, 6))]
    batch = trajectory(op, path + [path[-1]])
    if batch is None:
        return {"phase": "marker transfer unreachable"}
    yield batch

    def retained():
        return abs(op.measured_grip-pinch) < .055 and not op.ik_fail_run

    high = np.r_[goal, origin[2]+.125]
    if (not retained() or np.linalg.norm(op.site()[:3, 3]-high) > .025
            or (yield from op.go(high, rotation, tol=.005, limit=10)) > .009 or not retained()):
        return {"phase": "marker arrival unconfirmed"}

    # Tilt around the barrel, rather than the tool site. Aim the lower tip
    # inside the sloping wall, with clearance for the far end above the lip.
    if axis @ (goal-op.world_from_armbase()[:2, 3]) < 0:
        axis = -axis
    hinge = np.r_[axis[1], -axis[0], 0.]
    local = start[:3, :3].T @ (np.r_[center, support+.004] - origin)
    now = op.site()
    barrel_start = now[:3, 3] + now[:3, :3] @ local
    seat = np.r_[goal+.021*axis, support+.056]
    path = []
    for t in travel(24, 5):
        r = Rotation.from_rotvec(hinge*np.deg2rad(31)*t).as_matrix() @ rotation
        p = barrel_start + t*(seat-barrel_start)
        path.append((p - r @ local, r))
    batch = trajectory(op, path + [path[-1]]*3)
    if batch is None:
        return {"phase": "marker insertion unreachable"}
    yield batch

    pose = op.site()
    estimated = pose[:3, 3] + pose[:3, :3] @ local
    tip = estimated - .070 * pose[:3, :3] @ rotation.T @ np.r_[axis, 0.]
    print("Bowl pre-open", (estimated-np.r_[goal,support]).round(5),
          (tip-np.r_[goal,support]).round(5), round(op.measured_grip, 4), flush=True)
    if (not retained() or np.linalg.norm(estimated-seat) > .008
            or np.linalg.norm(pose[:3, :3]-r) > .065
            or not .009 < tip[2]-support < .036 or np.linalg.norm(tip[:2]-goal) > .050):
        return {"phase": "marker tip outside insertion window"}
    op.grip = 0.
    # Unload the pinch before the fingers sweep clear of the bowl.
    opening = np.repeat(op.hold(), 12, axis=0)
    opening[:4, 7] = [.82, .60, .35, .15]
    yield opening
    if op.measured_grip > .08:
        return {"phase": "marker opening unconfirmed"}
    yield from op.go(op.site()[:3, 3]+[0., 0., .09], r)
    yield from op.wait(16, r)
    return {"phase": "released"}
