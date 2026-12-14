"""Center the screwdriver before descent and minimize its free fall."""
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from molmo_rc8pairs.motion import move, low_pick, held, turn
from molmo_rc8pairs.clearance import open_front, release
from molmo_rc8pairs.vision import ordered, UP, norm


PROMPTS = {"middle_tool": "put the screwdriver in the drawer and close it"}


def install(routes=()):
    import policy
    import lab_repair
    if not routes:
        return
    if set(routes) != set(PROMPTS) or "middle_tool" in lab_repair.MOLMO_SKILLS:
        raise ValueError("unavailable tool route")
    prompt = PROMPTS["middle_tool"]
    if policy.ROUTES.get(prompt,"middle_tool") != "middle_tool":
        raise ValueError("prompt conflict")
    previous = lab_repair.previous_program

    def transfer(op, skill, settings):
        if skill != "middle_tool":
            return (yield from previous(op, skill, settings))
        try:
            return (yield from middle(op,ordered(op)))
        except (ValueError, ArithmeticError, cv2.error, np.linalg.LinAlgError) as error:
            op.request_flux = True
            return {"phase":str(error)}

    policy.ROUTES[prompt] = "middle_tool"
    policy.CALIBRATION.setdefault("middle_tool",policy.CALIBRATION["marker_beside"])
    lab_repair.previous_program = transfer
    lab_repair.MOLMO_SKILLS = lab_repair.MOLMO_SKILLS.union(PROMPTS)


def middle(op,views):
    from molmo_rc8pairs.vision import strip
    handle, out = open_front(op, views)
    side = np.array([out[1],-out[0],0.])
    source,axis = strip(views,True)
    center = source[:2]
    closing = np.cross(UP,axis)
    if (source-handle)@out < .115:
        raise ValueError("source behind drawer front")
    rotation = op.down_rotation(closing)
    yield from low_pick(op,center,rotation)
    yield from move(op,np.r_[center,1.103],rotation,stride=.022)
    held(op)
    grip = op.measured_grip
    direction = side if side@axis>0 else -side
    angle = np.arctan2(np.cross(axis,direction)[2],axis@direction)
    rotation = yield from turn(op,rotation,UP,angle)
    # Aim across the exposed drawer. The blue butt projects past the grasp,
    # so center the handle farther from the front corner before descending.
    destination = handle - .135*out - .038*direction
    yield from move(op,np.r_[destination[:2],1.103],rotation,stride=.018)
    yield from insert(op, destination, rotation, grip)
    # Approach the observed front from outside after withdrawing.
    approach = handle+.070*out
    # Move the open fingers beyond the drawer before turning. A
    # single quarter-turn IK target above the drawer can sweep
    # the hand back into the cabinet during the first joint step.
    outside=approach+.161*UP
    yield from move(op,outside,rotation,stride=.024)
    close_rot=op.down_rotation(side)
    delta=close_rot@rotation.T
    angle=np.arctan2(delta[1,0],delta[0,0])
    for yaw in np.linspace(0,angle,19)[1:]:
        yield from op.step(outside,Rotation.from_rotvec(yaw*UP).as_matrix()@rotation)
        if norm(op.site()[:3,3]-outside)>.014:
            raise ValueError("drawer turn drift")
    rotation=close_rot
    op.grip = 1.
    yield from move(op,approach+.161*UP,rotation)
    yield from close_tool(op, approach, out, rotation, move)
    return {"phase":"completed drawer push"}


def insert(op, handle_plane, rotation, grip):
    """Descend in the centered opening. Clear a confirmed rim stop once."""
    band = (.42, .83)
    goal = handle_plane + .003*UP
    recent = []
    for command in move(op, goal, rotation, stride=.012):
        yield command
        pose = op.site()
        point = pose[:3,3]
        if (op.ik_fail_run or op.grip != 1. or not band[0] < op.measured_grip < band[1]
                or abs(op.measured_grip-grip) >= .045):
            raise ValueError("tool descent lost grip or tracking")
        # A long tool can meet the lip with the wrist still above it.
        # Only back up on a settled, vertical, centered stop in that band.
        if (norm(point[:2]-goal[:2]) < .004 and norm(pose[:3,:3]-rotation) < .055
                and .050 < point[2]-handle_plane[2] < .105):
            recent.append(np.r_[point,op.measured_grip])
        else:
            recent.clear()
        if len(recent) >= 5:
            window = np.array(recent[-5:])
            if (norm(np.ptp(window[:,:3],axis=0)) < .0012
                    and np.ptp(window[:,3]) < .006):
                # Require a fresh convergence after backing off. Never
                # open against the stop or after a failed clearance move.
                goal = np.r_[goal[:2], np.median(window[:,2])+.016]
                break
    yield from release(op, goal, rotation, grip, band)


def close_tool(op, approach, out, upright, move):
    up = np.array([0., 0., 1.])
    # The grip command may only just have changed following the free-space
    # yaw. Finish closing the pads while pitching, before the descent.
    pivot = op.site()[:3, 3].copy()
    axis = np.cross(up, out)
    for angle in np.linspace(0., np.deg2rad(28), 8)[1:]:
        tilted = Rotation.from_rotvec(angle * axis).as_matrix() @ upright
        yield from op.step(pivot, tilted)
    yield from move(op, pivot, tilted)
    if op.measured_grip < .92:
        raise ValueError("tool push pad not closed")
    start = approach + .0067 * up
    yield from move(op, start, tilted, stride=.021)
    stroke = np.r_[np.linspace(.010, .040, 4), np.linspace(.0434, .244, 60),
                   np.linspace(.246, .266, 11), np.linspace(.2662, .270, 20)]
    for travel in stroke:
        goal = start - travel * out
        residual = op.site()[:3, 3] - goal
        if residual @ out > .015 or abs(residual[2]) > .006 or op.ik_fail_run >= 3:
            break
        yield from op.step(goal, tilted)
    yield from move(op, op.site()[:3, 3] + .060 * out, tilted, stride=.012)
    yield from op.wait(12, tilted)
