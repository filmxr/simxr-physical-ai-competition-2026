import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from lab_camera_policy import COLOR_RANGES, observed_near_tool, order_frames, rays, shoulder_order, stereo_point
from lab_skills import project
from lab_skills_extra import HALF, RIM_Z as BASKET_RIM_Z, locate, projected_rims
from lab_camera_policy import locate_on_plane
from lab_skills import visual_handle
from lab_sprint_knife import axis_from_handle
FIXTURE = 'KnifeInDrawerCameraStepLiftView'
FLOOR = 1.028
RIM = 1.13
UP = np.array([0.0, 0.0, 1.0])

def knife_in_drawer(op, cal, out, index, reverse):
    yield from op.wait(12)
    names = tuple(cal)
    feed = names[::-1] if reverse else names
    report = dict(reversed_input=reverse, motion=[], rim_estimate_m=RIM)

    def stop(phase):
        return dict(report, phase=phase)

    def raw():
        return order_frames(op.last_obs, cal, feed)
    options = []
    for order in (names, names[::-1]):
        mapped = order_frames(raw(), cal, order)
        red = stereo_point(mapped, cal, 'red', z_min=0.742, z_max=0.791, near=np.array([0.34, 0.18, 0.76]))
        if red is None or not 0.09 < red['xyz'][1] < 0.31 or red['stereo_gap_m'] > 0.025:
            continue
        drawer = visual_handle(mapped, cal, out, f'{FIXTURE}-{index}-{order[0]}')
        if drawer is not None:
            options.append((red['stereo_gap_m'], red['xyz'], drawer, order))
    if not options:
        return stop('drawer or stereo red handle unresolved')
    gap, handle, drawer, order = min(options, key=lambda x: x[0])

    def frames():
        return order_frames(raw(), cal, order)
    axis = axis_from_handle(handle, frames(), cal, np.arange(5, 56, 2))
    source = handle + 0.02 * axis
    source[2] = 0.757
    rotation = op.down_rotation(np.cross(UP, axis))
    report.update(order=order, initial_handle_m=handle.tolist(), stereo_gap_m=gap, axis=axis.tolist(), drawer_handle_m=drawer['centre'].tolist(), outward=drawer['outward'].tolist())

    def move(stage, target, tol=0.005, limit=120):
        start = op.site()[:3, 3].copy()
        residual = (yield from op.go(target, rotation, tol=tol, limit=limit))
        actual = op.site()[:3, 3].copy()
        error = float(np.linalg.norm(actual - target))
        report['motion'].append(dict(stage=stage, step=int(op.steps), target_m=target.tolist(), actual_m=actual.tolist(), delta_m=(actual - start).tolist(), go_error_m=float(residual), error_m=error, finger_bottom_m=float(op.finger_bottom())))
        return not op.done and max(error, residual) <= tol + 0.008
    if not (yield from move('approach', source + 0.17 * UP, 0.009)):
        return stop('approach blocked')
    depth = op.site()[2, 3] - op.finger_bottom()
    if not (yield from move('pick', source + depth * UP)):
        return stop('handle unreachable')
    op.grip = 1.0
    yield from op.wait(20, rotation)
    grasp = op.site().copy()
    origin = grasp[:3, 3]
    report.update(grasp_m=origin.tolist(), finger_depth_m=float(depth))
    local_handle = grasp[:3, :3].T @ (handle - origin)
    local_axis = grasp[:3, :3].T @ axis
    misses = 0
    stereo_rise = 0.0

    def track():
        nonlocal misses, stereo_rise
        site = op.site().copy()
        pos, basis = (site[:3, 3], site[:3, :3])
        expected = pos + basis @ local_handle
        entry = report['motion'][-1]
        entry.update(lift_m=float(pos[2] - origin[2]), predicted_handle_m=expected.tolist())
        for attempt in range(3):
            views = frames()
            seen = stereo_point(views, cal, 'red', z_min=expected[2] - 0.04, z_max=expected[2] + 0.04, near=expected)
            if seen is not None and seen['stereo_gap_m'] < 0.025 and (np.linalg.norm(seen['xyz'] - expected) < 0.036):
                stereo_rise = float(seen['xyz'][2] - handle[2])
                entry.update(stereo_gap_m=seen['stereo_gap_m'], observed_rise_m=stereo_rise)
                misses = 0
                break
            seen = observed_near_tool(views, cal, 'red', expected)
            if attempt == 2 or op.done:
                if seen is None:
                    entry['observation'] = 'missing'
                    return None
                entry['single_view'] = seen['single_view']
                misses += 1
                break
            yield from op.wait(3, rotation)
        entry.update(observation=seen['xyz'].tolist(), retries=attempt, prior_error_m=float(np.linalg.norm(seen['xyz'] - expected)))
        if misses > 3 or op.done:
            return None
        measured = op.site().copy()
        basis = measured[:3, :3]
        predicted = measured[:3, 3] + basis @ local_handle
        centre = predicted if misses else 0.5 * (seen['xyz'] + predicted)
        direction = basis @ local_axis
        ends = centre + np.array([[-0.055], [0.16]]) * direction
        low_z = min(predicted[2], seen['xyz'][2])
        blade_bottom = low_z + min(-0.055 * direction[2], 0.16 * direction[2]) - 0.02
        bottom = min(float(blade_bottom), float(op.finger_bottom()))
        entry.update(ends_m=ends.tolist(), blade_lower_bound_m=float(blade_bottom), clearance_m=bottom - RIM, last_stereo_rise_m=stereo_rise)
        return (centre, direction, bottom)
    column = origin.copy()
    view_shifted = False
    for rise in (0.09, 0.18, 0.24, 0.295, 0.335, 0.365, 0.39, 0.405, 0.42, 0.43):
        if not (yield from move('vertical lift', column + rise * UP, 0.006, 130)):
            return stop('vertical lift blocked')
        tracked = (yield from track())
        traveled = float(op.site()[2, 3] - origin[2])
        if traveled < rise - 0.014:
            return stop('insufficient measured lift')
        if rise >= 0.18 and stereo_rise < traveled - 0.083 and (not view_shifted) and (rise < 0.335):
            view_shifted = True
            here = op.site()[:3, 3].copy()
            if (yield from move('reacquire at offset view', here + [-0.021, 0.028, 0.0], 0.006, 65)):
                column[:2] = op.site()[:2, 3]
                misses = 0
                second = (yield from track())
                if second is not None:
                    tracked = second
        if tracked is None or (rise >= 0.335 and stereo_rise < 0.206):
            return stop('lift retention unconfirmed')
        centre, direction, bottom = tracked
        if bottom >= RIM + 0.012 and stereo_rise >= traveled - 0.055:
            break
    else:
        return stop('clearance or stereo rise insufficient at lift cap')
    outward = drawer['outward']
    side = np.array([outward[1], -outward[0], 0.0])
    if side @ direction < 0:
        side *= -1
    yaw = np.arctan2(np.cross(direction, side)[2], direction @ side)
    rotation = Rotation.from_rotvec(UP * yaw).as_matrix() @ rotation
    pivot = op.site()[:3, 3].copy()
    yield from op.wait(22, rotation)
    if not (yield from move('yaw in place', pivot)):
        return stop('alignment drift')
    tracked = (yield from track())
    if tracked is None or tracked[2] < RIM + 0.008 or stereo_rise < op.site()[2, 3] - origin[2] - 0.055:
        return stop('clearance lost after alignment')
    centre, direction, bottom = tracked
    report.update(yaw_deg=float(np.rad2deg(yaw)), aligned_axis=direction.tolist())
    if direction @ side < 0.99:
        return stop('blade not parallel to drawer')
    goal = drawer['centre'] - 0.095 * outward - 0.0525 * side
    goal[2] = FLOOR + 0.026
    report['release_handle_target_m'] = goal.tolist()
    start = op.site()[:3, 3].copy()
    carry = start + (goal - centre) * [1.0, 1.0, 0.0]
    for fraction in (0.5, 1.0):
        if not (yield from move('transfer', start + fraction * (carry - start), 0.006, 135)):
            return stop('transfer blocked')
        tracked = (yield from track())
        if tracked is None or tracked[2] < RIM + 0.005:
            return stop('transfer retention or clearance lost')
        centre, direction, bottom = tracked
        if direction @ side < 0.99:
            return stop('blade rotated during transfer')
    if np.linalg.norm(centre[:2] - goal[:2]) > 0.019:
        return stop('off centre above drawer')
    above = op.site()[:3, 3].copy()
    drop = min(centre[2] - goal[2], op.finger_bottom() - FLOOR - 0.01)
    if drop <= 0 or not (yield from move('shallow descent', above - drop * UP)):
        return stop('descent blocked')
    release = op.site()[:3, 3].copy()
    release_z = float(centre[2] + release[2] - above[2])
    report['estimated_release_handle_z_m'] = release_z
    if not FLOOR + 0.012 <= release_z <= FLOOR + 0.045 or op.finger_bottom() < FLOOR + 0.003:
        return stop('release height outside window')
    op.grip = 0.0
    yield from op.wait(17, rotation)
    retreat = op.site()[:3, 3].copy()
    retreat[2] = above[2]
    if not (yield from move('vertical withdrawal', retreat, 0.008)) or op.finger_bottom() < RIM + 0.008:
        return stop('released but vertical withdrawal blocked')
    yield from op.wait(20, rotation)
    inserted = locate_on_plane(frames(), cal, 'red', FLOOR + 0.011, ((0.26, 0.58), (-0.34, 0.03)))
    report['placed_handle_m'] = None if inserted is None else inserted['xyz'].tolist()
    report['confirmed_handle'] = bool(inserted is not None and np.linalg.norm(inserted['xyz'][:2] - goal[:2]) < 0.061)
    return stop('released and withdrawn')
