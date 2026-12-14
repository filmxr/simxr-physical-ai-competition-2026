"""Feedback motion primitives in RC7 calibration coordinates."""
import numpy as np
from lab_remaining_vision import TABLE, UP, norm, bowl_layout


def move(op, target, rotation, stride=.025, tol=.004, limit=64):
    for _ in range(limit):
        pose = op.site()
        delta = target - pose[:3,3]
        gap = norm(delta)
        if gap < tol and norm(pose[:3,:3]-rotation) < .055:
            return
        if op.ik_fail_run >= 4:
            break
        yield from op.step(pose[:3,3]+delta*min(1.,stride/max(gap,1.e-7)),rotation)
    raise ValueError(f"pose residual {gap:.4f} m")


def pinch(op, point, rotation):
    yield from move(op,point,rotation,stride=.013,tol=.0024)
    for i in range(1,8):
        op.grip = i/7.
        yield from op.step(point,rotation)
    yield from op.wait(4,rotation)


def held(op):
    if not .035 < op.measured_grip < .992:
        raise ValueError(f"grip unconfirmed {op.measured_grip:.4f}")


def let_go(op,rotation):
    op.grip = 0.
    yield from op.wait(8,rotation)


def fill_bowl(op, views):
    blocks,bowl = bowl_layout(views)
    print("Lab fit bowl",np.round(blocks+[bowl],4).tolist(),flush=True)
    # Clear the source nearest the bowl first. Spread the drops over the floor.
    rotation = op.down_rotation([0.,1.])
    for block,offset in zip(blocks,[(.023,.014),(-.022,.014),(0.,-.024)]):
        pick = np.r_[block[:2],TABLE+.017]
        yield from move(op,pick+.117*UP,rotation)
        yield from pinch(op,pick,rotation)
        yield from move(op,pick+.111*UP,rotation,stride=.016)
        held(op)
        target = np.r_[bowl[:2]+offset,TABLE+.096]
        yield from move(op,target+.034*UP,rotation)
        yield from move(op,target,rotation,stride=.012)
        held(op)
        yield from let_go(op,rotation)
        yield from move(op,target+.064*UP,rotation)
    return {"phase":"released"}


def extract(op, views, is_bottle):
    if is_bottle:
        from bottle_neck import transfer
        return (yield from transfer(op, views))
    from lab_remaining_vision import cube, bottle, box_rim
    if is_bottle:
        cap, axis, bottom = bottle(views)
        center = (cap+bottom)/2
        rotation = op.down_rotation(np.cross(UP,axis))
        # The base can roll away slightly during the approach. Pinch farther
        # down the barrel so its heavy end comes off the floor with the cap.
        target = np.r_[center[:2]-.041*axis[:2],TABLE+.039]
    else:
        center, closing = cube(views)
        rotation = op.down_rotation(closing)
        target = np.r_[center[:2],TABLE+.037]
    rim, yaw = box_rim(views,center)
    frame = np.array([[np.cos(yaw),-np.sin(yaw)],[np.sin(yaw),np.cos(yaw)]])
    margin = [.152,.193]-np.abs((target[:2]-rim)@frame)
    if min(margin)<.071:
        raise ValueError("insufficient rim clearance")
    print("Lab fit bin",target.round(4),rim.round(4),np.round(yaw,3),flush=True)
    yield from move(op,target+.206*UP,rotation)
    yield from pinch(op,target,rotation)
    lift = target+(.246 if is_bottle else .205)*UP
    yield from move(op,lift,rotation,stride=.009 if is_bottle else .015)
    held(op)
    if is_bottle:
        from lab_remaining_vision import ordered, bottle_pitch
        pivot=op.site()[:3,3]
        pitch=bottle_pitch(ordered(op),pivot,axis,norm(cap[:2]-target[:2]))
        if abs(pitch)>.17:
            rotation=yield from turn(op,rotation,np.cross(UP,axis),pitch)
            pitch=bottle_pitch(ordered(op),op.site()[:3,3],axis,norm(cap[:2]-target[:2]))
        if abs(pitch)>.30:
            raise ValueError("barrel not level after lift")
    # Choose the table region past the positive-Y extent of the fitted box.
    end = np.r_[rim+[0.,.441],lift[2]]
    yield from move(op,end,rotation,stride=.014)
    held(op)
    yield from move(op,np.r_[end[:2],target[2]+.006],rotation,stride=.012)
    yield from let_go(op,rotation)
    yield from move(op,end,rotation)
    return {"phase":"released"}


def low_pick(op,center,rotation):
    # Reuse the two observed support bands and calibrated grip-dependent pad depth.
    from lab_marker_geometry import _support_height
    yield from move(op,np.r_[center,TABLE+.134],rotation)
    depth = op.site()[2,3]-op.finger_bottom()
    floor = yield from _support_height(op,center,rotation,depth)
    if floor is None:
        raise ValueError("table support unresolved")
    for i in range(31):
        site = op.site()[:3,3]
        gap = op.finger_bottom()-floor
        if not -.003 < gap < .011 or norm(site[:2]-center)>.007:
            raise ValueError("pad clearance")
        op.grip = min(1.,(i+1)/16)
        yield from op.step(np.r_[center,site[2]+np.clip(.0016-gap,-.0017,.0017)],rotation)
    yield from op.wait(4,rotation)
    return floor


def turn(op,rotation,axis,angle):
    from scipy.spatial.transform import Rotation
    pivot = op.site()[:3,3]
    for step in np.linspace(0,angle,max(3,int(abs(angle)/.07)+1))[1:]:
        goal = Rotation.from_rotvec(axis*step).as_matrix()@rotation
        yield from op.step(pivot,goal)
        yield from op.wait(1,goal)
    yield from move(op,pivot,goal)
    held(op)
    return goal


def middle(op,views,skill):
    from lab_drawer_geometry import drawer_front
    from lab_remaining_vision import cube,strip
    front = drawer_front([im for im,_ in views],op.calibration,False,middle=True)
    if front is None:
        raise ValueError("middle handle unresolved")
    handle,out = front
    side = np.array([out[1],-out[0],0.])
    block = skill=="middle_cube"
    if block:
        source,closing = cube(views,drawer=True)
        center = source[:2]
    else:
        source,axis = strip(views,skill=="middle_tool")
        center = source[:2]
        closing = np.cross(UP,axis)
    if (source-handle)@out < .115:
        raise ValueError("source behind drawer front")
    print("Lab fit middle",source.round(4),handle.round(4),out.round(4),flush=True)
    rotation = op.down_rotation(closing)
    if block:
        pick = np.r_[center,TABLE+.034]
        yield from move(op,pick+.12*UP,rotation)
        yield from pinch(op,pick,rotation)
        floor = TABLE
    else:
        floor = yield from low_pick(op,center,rotation)
    start = op.site()[:3,3]
    yield from move(op,np.r_[center,1.103],rotation,stride=.017 if block else .022)
    held(op)
    destination = handle-(.134 if block else .108)*out
    if not block:
        # Keep the long axis across the drawer during release.
        direction = side if side@axis>0 else -side
        angle = np.arctan2(np.cross(axis,direction)[2],axis@direction)
        rotation = yield from turn(op,rotation,UP,angle)
        destination -= .044*direction
    yield from move(op,np.r_[destination[:2],1.103],rotation,stride=.018)
    held(op)
    goal = np.r_[destination[:2],start[2]+(.903-floor)+(.014 if block else .008)]
    yield from move(op,goal,rotation,stride=.012)
    for opening in np.linspace(.90,0.,10):
        op.grip = float(opening)
        yield from op.step(goal,rotation)
    yield from op.wait(6,rotation)
    yield from move(op,np.r_[destination[:2],1.116],rotation,stride=.014)
    if skill != "middle_fork":
        # Approach the observed front from outside after withdrawing.
        approach = handle+.070*out
        if not block:
            # Move the open fingers beyond the drawer before turning. A
            # single quarter-turn IK target above the drawer can sweep
            # the hand back into the cabinet during the first joint step.
            outside=approach+.161*UP
            yield from move(op,outside,rotation,stride=.024)
            close_rot=op.down_rotation(side)
            delta=close_rot@rotation.T
            angle=np.arctan2(delta[1,0],delta[0,0])
            from scipy.spatial.transform import Rotation
            for yaw in np.linspace(0,angle,19)[1:]:
                yield from op.step(outside,Rotation.from_rotvec(yaw*UP).as_matrix()@rotation)
                if norm(op.site()[:3,3]-outside)>.014:
                    raise ValueError("drawer turn drift")
            rotation=close_rot
        else:
            rotation=op.down_rotation(side)
        op.grip = 1.
        yield from move(op,approach+.161*UP,rotation)
        approach[2] += op.site()[2,3]-op.finger_bottom()-.016
        yield from move(op,approach,rotation)
        increment=.0018 if block else .0031
        for distance in np.arange(increment,.327,increment):
            target = approach-distance*out
            if (op.site()[:3,3]-target)@out>.026 or op.ik_fail_run>=4:
                break
            yield from op.step(target,rotation)
        yield from op.go(op.site()[:3,3]+.060*out,rotation,limit=24)
        yield from op.wait(10,rotation)
        return {"phase":"completed drawer push"}
    return {"phase":"released"}


def spoon_sequence(op,views):
    from lab_remaining_vision import strip,cup,ordered
    red,axis = strip(views)
    receiver = cup(views)
    if norm(red-receiver)<.20:
        raise ValueError("cup and spoon overlap")
    rotation = op.down_rotation(np.cross(UP,axis))
    print("Lab fit sequence",red.round(4),axis.round(4),receiver.round(4),flush=True)
    source = red[:2]-.018*axis[:2]
    floor = yield from low_pick(op,source,rotation)
    rim = np.r_[receiver[:2],floor+.080]
    grasp = op.site()
    reach = np.r_[source,floor+.005]+.115*axis
    local = grasp[:3,:3].T@(reach-grasp[:3,3])
    yield from move(op,grasp[:3,3]+.215*UP,rotation,stride=.013)
    held(op)
    rotation = yield from turn(op,rotation,np.cross(axis,-UP),np.deg2rad(80))
    point = rim+.003*axis-rotation@local
    yield from move(op,point+.058*UP,rotation,stride=.016)
    held(op)
    # Seat the spoon below the lip while it is still grasped. The terminal
    # command may leave several millimetres of tracking error.
    yield from move(op,point-.067*UP,rotation,stride=.008,tol=.0025)
    held(op)
    yield from let_go(op,rotation)
    yield from move(op,point+.130*UP,rotation)
    yield from op.wait(9,rotation)
    # Require a fresh, stationary stereo observation of the exposed end.
    first = strip(ordered(op),raised=True)
    yield from op.wait(6,rotation)
    red = strip(ordered(op),raised=True)
    if (norm(red-first)>.006 or norm(red[:2]-rim[:2])>.082
            or not .008<red[2]-rim[2]<.113):
        raise ValueError("exposed end unresolved")
    lean = red-rim
    direction = lean if norm(lean[:2])>.009 else axis
    down = op.down_rotation(np.cross(UP,direction))
    # Undo the pitch in free space before approaching the exposed end.
    # An abrupt orientation change previously drove the hand to table level.
    from scipy.spatial.transform import Rotation
    delta=Rotation.from_matrix(down@rotation.T).as_rotvec()
    pivot=op.site()[:3,3].copy()
    for alpha in np.linspace(0,1,int(np.ceil(norm(delta)/.09))+1)[1:]:
        yield from op.step(pivot,Rotation.from_rotvec(alpha*delta).as_matrix()@rotation)
        if norm(op.site()[:3,3]-pivot)>.025:
            raise ValueError("cup withdrawal drift")
    rotation=down
    pickup = np.r_[red[:2],max(rim[2]+.025,red[2]-.002)]
    yield from move(op,pickup+.118*UP,rotation)
    yield from pinch(op,pickup,rotation)
    yield from move(op,pickup+.120*UP,rotation,stride=.012)
    held(op)
    goal = pickup-.184*np.r_[rim[:2]/norm(rim[:2]),0.]
    yield from move(op,goal+.120*UP,rotation,stride=.017)
    yield from move(op,goal+.009*UP,rotation,stride=.009)
    held(op)
    yield from let_go(op,rotation)
    yield from move(op,goal+.132*UP,rotation)
    return {"phase":"released"}
