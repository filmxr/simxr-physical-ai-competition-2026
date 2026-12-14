"""Feedback motion primitives in RC7 calibration coordinates."""
import numpy as np
from scipy.spatial.transform import Rotation
from .vision import TABLE, UP, norm, bowl_layout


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


def _first_pinch(op, pick, rotation):
    """Keep the ordinary pinch unless the open pads settle on the high plane."""
    initial = op.finger_bottom()
    pads = []
    aligned = 0
    for action in pinch(op, pick, rotation):
        yield action
        if op.grip != 0.:
            continue
        if op.ik_fail_run or not 0. <= op.measured_grip <= .045:
            # Never convert a tracking or gripper fault into a height estimate.
            initial = None
        if initial is None:
            continue
        pose = op.site()
        pads.append(op.finger_bottom())
        vertical = (pose[2,2] <= -.998 and norm(pose[:3,:3]-rotation) < .055
                    and norm(pose[:2,3]-pick[:2]) < .0024)
        aligned = aligned+1 if vertical else 0
        if aligned < 5 or np.ptp(pads[-5:]) >= .00035:
            continue
        stop = float(np.median(pads[-5:]))
        if (initial-stop > .004 and abs(stop-(TABLE+.015)) <= .002
                and pick[2] < pose[2,3] < stop+.007
                and norm(pose[:3,3]-pick) >= .0024):
            # Interrupt only the open descent. Reacquire the full 17 mm
            # clearance with the ordinary convergence check before closing.
            yield from pinch(op, pick+(stop-TABLE)*UP, rotation)
            return stop
    return TABLE


def fill_bowl(op, views):
    blocks,bowl = bowl_layout(views)
    print("Lab fit bowl",np.round(blocks+[bowl],4).tolist(),flush=True)
    # Clear the source nearest the bowl first. Spread the drops over the floor.
    rotation = op.down_rotation([0.,1.])
    support = TABLE
    for index,(block,offset) in enumerate(zip(blocks,[(.023,.014),(-.022,.014),(0.,-.024)])):
        pick = np.r_[block[:2],support+.017]
        yield from move(op,pick+.117*UP,rotation)
        if index == 0:
            support = yield from _first_pinch(op,pick,rotation)
            pick[2] = support+.017
        else:
            yield from pinch(op,pick,rotation)
        yield from move(op,pick+.111*UP,rotation,stride=.016)
        held(op)
        target = np.r_[bowl[:2]+offset,support+.096]
        yield from move(op,target+.034*UP,rotation)
        yield from move(op,target,rotation,stride=.012)
        held(op)
        yield from let_go(op,rotation)
        yield from move(op,target+.064*UP,rotation)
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
    from .vision import cube,strip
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
        source,axis = strip(views,False)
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
        from .fork_approach import approach, check_fork
        check_fork(views, source)
        yield from approach(op, center, rotation, handle, out)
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
    if block:
        # Keep the palm clear of the upper drawer during the final push.
        approach = handle + .070 * out
        rotation = op.down_rotation(side)
        op.grip = 1.
        yield from move(op, approach + .161 * UP, rotation)
        yield from close(op, approach, out, rotation, move)
        return {"phase": "completed drawer push"}
    return {"phase": "released"}


def close(op, approach, out, upright, move):
    up = np.array([0., 0., 1.])
    # Measure closed-pad depth in the calibrated vertical pose. When the palm
    # rolls away from the upper drawer the lower pad corner sweeps down.
    depth = op.site()[2, 3] - op.finger_bottom()
    if not .008 < depth < .035 or op.measured_grip < .92:
        raise ValueError("drawer push pad not closed")
    pivot = op.site()[:3, 3].copy()
    axis = np.cross(up, out)
    for angle in np.linspace(0., np.deg2rad(28), 9)[1:]:
        tilted = Rotation.from_rotvec(angle * axis).as_matrix() @ upright
        yield from op.step(pivot, tilted)
    yield from move(op, pivot, tilted)
    start = approach + (depth - .012) * up
    yield from move(op, start, tilted, stride=.017)
    # First contact is about 53 mm into the approach. Finish just short of
    # the rail stop. Back off promptly if the measured hand stops following.
    # Ease into the stop. A fast unloading pulse can leave a closed
    # drawer without a supported, settled interval before withdrawal.
    stroke = np.r_[np.linspace(.0025, .25, 100),
                   np.linspace(.2513, .2656, 12),
                   np.linspace(.2658, .274, 42)]
    for travel in stroke:
        goal = start - travel * out
        residual = op.site()[:3, 3] - goal
        if residual @ out > .009 or abs(residual[2]) > .006 or op.ik_fail_run >= 3:
            break
        yield from op.step(goal, tilted)
    yield from move(op, op.site()[:3, 3] + .060 * out, tilted, stride=.012)
    yield from op.wait(12, tilted)
