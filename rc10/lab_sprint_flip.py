import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from lab_camera_policy import observed_near_tool, order_frames, shoulder_order, stereo_point
from lab_carry import trajectory, travel


def _single_cup(op, cal):
    """Reject multiple cups, inconsistent rays or an empty view before the setup holds."""
    for image in op.shoulder_images:
        hsv = cv2.cvtColor(image[150:338, 165:480], cv2.COLOR_RGB2HSV)
        mask = cv2.inRange(hsv, (0, 71, 39), (179, 255, 255))
        blobs = cv2.connectedComponentsWithStats(mask)[2][1:]
        if sum(b[4] > 45 for b in blobs) != 1:
            return False
    raw = op.last_obs
    order = shoulder_order(raw, cal, ('blue',))
    if order is None or np.ptp(op.wrist_image) < 24:
        return False
    mapped = order_frames(raw, cal, order)
    cup = stereo_point(mapped, cal, 'blue', z_min=.751, z_max=.846)
    return cup is not None and cup['stereo_gap_m'] < .018


def _held_turn(op, axis, angle, count, grip):
    pose = op.site()
    path = [(pose[:3, 3], Rotation.from_rotvec(axis * angle * t).as_matrix() @ pose[:3, :3])
            for t in travel(count, 4)]
    batch = trajectory(op, path + [path[-1]]*2)
    if batch is None:
        return False
    yield batch

    def retained():
        return (.06 < op.measured_grip < .65 and abs(op.measured_grip-grip) < .080
                and np.linalg.norm(op.site()[:3, 3] - pose[:3, 3]) < .012)

    goal = path[-1][1]
    measured = op.site()[:3, :3]
    if not retained():
        return False
    if np.linalg.norm(measured - goal) >= .16:
        # A rate-limited roll can still be converging at the last reply.
        # Continue only the same motion about the commanded world axis.
        error = Rotation.from_matrix(goal @ measured.T).as_rotvec()
        lag = float(error @ axis)
        if (not .0 < lag <= .48 or np.linalg.norm(error - lag * axis) > .035
                or op.ik_fail_run or op.done):
            return False
        print(f"Flip completing turn lag={lag:.4f} grip={op.measured_grip:.4f}", flush=True)
        # Keep the endpoint, not op.hold(), which would brake at the lagged pose.
        yield np.repeat(batch[-1:], 6, axis=0)
    return retained() and np.linalg.norm(op.site()[:3, :3] - goal) < .16


def rotate_in_place(op, axis, angle, max_step=0.035):
    pose = op.site()
    for alpha in np.linspace(0, angle, int(np.ceil(abs(angle) / max_step)) + 1)[1:]:
        goal = Rotation.from_rotvec(axis * alpha).as_matrix() @ pose[:3, :3]
        yield from op.step(pose[:3, 3], goal)
        if op.ik_fail_run >= 8 or op.done:
            break
UP = np.array([0.0, 0.0, 1.0])

def flip_cup(op, cal, index):
    if not getattr(op, "robolab_flip", False) and not _single_cup(op, cal):
        return {'phase': 'single blue cup unresolved'}
    yield from op.wait(12)
    # Keep the sprint signature. Infer both views from RGB alone.
    raw = lambda: op.last_obs
    order = shoulder_order(raw(), cal, ('blue',))
    if order is None:
        return {'phase': 'camera order or cup unresolved'}
    frames = lambda: order_frames(raw(), cal, order)
    estimate = stereo_point(frames(), cal, 'blue', z_min=0.751, z_max=0.846)
    if estimate is None:
        return {'phase': 'cup not visible'}
    start = np.r_[estimate['xyz'][:2], 0.75]
    radial = start - op.world_from_armbase()[:3, 3]
    radial[2] = 0.0
    sideways = np.cross(UP, radial)
    sideways /= np.linalg.norm(sideways)
    if sideways[1] * radial[1] < 0:
        sideways *= -1
    closing = np.cross(UP, sideways)
    down = op.down_rotation(closing)
    robolab = getattr(op, "robolab_flip", False)
    # A shallower approach leaves the flange higher after inversion.
    angle = np.deg2rad(75) if robolab else np.pi / 4
    tilted = Rotation.from_rotvec(-closing * angle).as_matrix() @ down
    direction = tilted[:, 2]
    tip = start + [0.0, 0.0, 0.02]
    yield from op.go(tip - 0.15 * direction + 0.085 * UP, tilted, tol=0.012, limit=120)
    depth = (op.site()[2, 3] - op.finger_bottom()) / max(0.45, abs(direction[2]))
    pick = tip - direction * max(0.015, depth - 0.005)
    if robolab:
        # Bring the pad onto the cup sidewall before closing.
        pick = start + .031 * UP - .006 * sideways
    if (yield from op.go(pick, tilted, tol=0.005, limit=115)) > 0.015:
        return {'phase': 'approach failed'}
    op.grip = 1.0
    yield from op.wait(10, tilted)
    grasp = op.site()
    relative_up = grasp[:3, :3].T @ UP
    relative_center = grasp[:3, :3].T @ (start + [0.0, 0.0, 0.04] - grasp[:3, 3])
    yield from op.go(pick + 0.22 * UP, tilted, tol=0.01, limit=135)
    tool = op.site()
    expect = tool[:3, 3] + tool[:3, :3] @ relative_center
    seen = stereo_point(frames(), cal, 'blue', z_min=0.9, z_max=1.09, near=expect)
    if seen is None:
        seen = observed_near_tool(frames(), cal, 'blue', expect)
    if seen is None:
        return {'phase': 'blue cup not retained'}
    # Use one uninterrupted 15 Hz reply per arc. Pauses partway through
    # the roll allowed the cup to slide toward the ends of the fingers.
    turn_step = .035 if robolab else .105
    if not robolab:
        grip = op.measured_grip
        if not .06 < grip < .65 or not (yield from _held_turn(op, tool[:3, 2], np.pi, 30, grip)):
            return {'phase': 'cup roll grip or pose lost'}
        current = op.site()[:3, :3] @ relative_up
        axis = np.cross(current, -UP)
        if current @ sideways > -.65 or np.linalg.norm(axis) < .5:
            return {'phase': 'cup roll incomplete'}
        angle_left = np.arccos(np.clip(-current[2], -1., 1.))
        if not (yield from _held_turn(op, axis / np.linalg.norm(axis), angle_left, 23, grip)):
            return {'phase': 'cup pitch grip or pose lost'}
    else:
        yield from rotate_in_place(op, tool[:3, 2], np.pi, turn_step)
        if op.site()[:3, :3] @ relative_up @ sideways > -.7 * np.sin(2 * angle):
            op.ik_fail_run = 0
            yield from rotate_in_place(op, tool[:3, 2], -2.0 * np.pi, turn_step)
        pitch = np.cross(op.site()[:3, 2], sideways)
        if np.linalg.norm(pitch) > .05:
            sweep = np.pi - 2*angle - np.deg2rad(17)
            yield from rotate_in_place(op, pitch / np.linalg.norm(pitch), sweep, turn_step)
    for _ in range(3):
        current = op.site()[:3, :3] @ relative_up
        dot = float(np.clip(current @ -UP, -1.0, 1.0))
        axis = np.cross(current, -UP)
        if dot > (.95 if robolab else .989) or np.linalg.norm(axis) < 0.0001:
            break
        correction = np.arccos(dot) - (np.deg2rad(17) if robolab else 0.)
        yield from rotate_in_place(op, axis / np.linalg.norm(axis), min(0.7, correction), turn_step)
    tool = op.site()
    current = tool[:3, :3] @ relative_up
    if current[2] > -0.92:
        return {'phase': 'kinematic inversion remained incomplete', 'estimated_up_z': float(current[2])}
    expect = tool[:3, 3] + tool[:3, :3] @ relative_center
    final_seen = stereo_point(frames(), cal, 'blue', z_min=0.895, z_max=1.13, near=expect)
    if final_seen is None:
        final_seen = observed_near_tool(frames(), cal, 'blue', expect)
    if final_seen is None:
        return {'phase': 'cup not visible after turn'}
    half_height = 0.04 * abs(current[2]) + 0.039 * np.linalg.norm(current[:2])
    if final_seen.get('stereo_gap_m', np.inf) < 0.012:
        error_z = float(np.clip(final_seen['xyz'][2] - expect[2], -0.018, 0.018))
    else:
        error_z = 0.0
    drop = max(0.0, expect[2] + 0.55 * error_z - 0.75 - half_height - 0.004)
    initial = tool[:3, 3].copy()
    if robolab:
        # Choose the path while the wrist is still clear of the table.
        from lab_cup_rim import recover_flip
        error = yield from recover_flip(op, initial - drop * UP, tool[:3, :3], relative_up)
        if error > .018:
            return {"phase": "cup descent remained unreachable", "descent_error_m": float(error)}
        tool = op.site()
        yield from op.wait(12, tool[:3, :3])
    else:
        # With the tool pointing up, the wrist can run out of clearance
        # before the rim reaches the table. Stop on lost vertical progress.
        target = initial - drop * UP
        rotation = tool[:3, :3]
        for _ in range(6):
            before = op.site()[2, 3]
            error = yield from op.go(target, rotation, tol=.006, limit=6)
            if error < .008 or before - op.site()[2, 3] < .004:
                break
        print(f"Flip descent requested={drop:.4f} residual={error:.4f}", flush=True)
        yield np.repeat(op.hold(), 8, axis=0)
        rest = op.site()
        yield np.repeat(op.hold(), 4, axis=0)
        # A vertical free release needs a stationary grasp and a fresh blue
        # observation near the cup, even when descent made no progress.
        pose = op.site()
        current = pose[:3, :3] @ relative_up
        expect = pose[:3, 3] + pose[:3, :3] @ relative_center
        distance = expect[2] - .75 - half_height
        stable = (np.linalg.norm(pose[:3, 3] - rest[:3, 3]) < .003
                  and np.linalg.norm(pose[:3, :3] - rest[:3, :3]) < .035)
        if (not stable or current[2] > -.97 or not -.010 <= distance <= .215
                or not .06 < op.measured_grip < .65 or op.ik_fail_run >= 8):
            return {'phase': 'inverted release pose unconfirmed'}
        visible = observed_near_tool(frames(), cal, 'blue', expect)
        if visible is None:
            return {'phase': 'cup missing at release'}
        print(f"Flip opening up_z={current[2]:.4f} clearance={distance:.4f} "
              f"ray_gap={visible['tool_prior_gap_m']:.4f}", flush=True)
    if robolab:
        for opening in (0.75, 0.5, 0.25, 0.0):
            op.grip = opening
            yield from op.wait(3, tool[:3, :3])
    else:
        op.grip = 0.
        opening = np.repeat(op.hold(), 12, axis=0)
        opening[:, 7] = np.repeat([.75, .50, .25, 0.], 3)
        yield opening
    yield from op.wait(14, tool[:3, :3])
    if robolab:
        # Back the open pads away horizontally before crossing the rim.
        away = -tool[:3, 2].copy()
        away[2] = 0.
        yield from op.go(op.site()[:3, 3] + .065 * away, tool[:3, :3], tol=.006, limit=70)
    raised = op.site()[:3, 3] + 0.1 * UP
    yield from op.go(raised, tool[:3, :3], tol=0.009, limit=115)
    if op.finger_bottom() > 0.856:
        yield from op.go(op.site()[:3, 3] - 0.07 * sideways, tool[:3, :3], tol=0.01, limit=105)
    yield from op.wait(32)
    return {'phase': 'released after settling', 'estimated_up_z': float(current[2]), 'drop_m': float(drop), 'descent_error_m': float(error), 'camera_height_offset_m': error_z}
