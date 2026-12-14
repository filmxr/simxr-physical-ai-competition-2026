# Generated from the documented twin policy sources by package_twin_policies.py.
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from lab_camera_policy import (
    image_candidates, locate_on_plane, observed_near_tool, order_frames,
    rays, shoulder_order, stereo_point,
)

HANDLE_Z = 1.0764
X0, Y0 = (0.255, -0.175)
SCALE = 0.001
WIDTH, HEIGHT = (350, 220)

def project(world, rgb, calibration):
    m = np.asarray(calibration['camera_to_world'])
    local = (world - m[:3, 3]) @ m[:3, :3]
    height, width = rgb.shape[:2]
    focal = height / (2 * np.tan(np.deg2rad(calibration['vertical_fov_deg']) / 2))
    return np.c_[focal * local[:, 0] / local[:, 2] + (width - 1) / 2, focal * local[:, 1] / local[:, 2] + (height - 1) / 2]

def handle_detections(rgb, cal):
    corners = np.array([[X0, Y0, HANDLE_Z], [X0 + WIDTH * SCALE, Y0, HANDLE_Z], [X0, Y0 + HEIGHT * SCALE, HANDLE_Z], [X0 + WIDTH * SCALE, Y0 + HEIGHT * SCALE, HANDLE_Z]])
    pixels = project(corners, rgb, cal).astype('float32')
    h = cv2.getPerspectiveTransform(pixels, np.float32([[0, 0], [WIDTH, 0], [0, HEIGHT], [WIDTH, HEIGHT]]))
    image = cv2.warpPerspective(rgb, h, (WIDTH, HEIGHT))
    grey = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    filtered = cv2.GaussianBlur(grey, (3, 3), 0)
    dark = (filtered < 32).astype('uint8')
    nearby = cv2.blur(dark.astype('float32'), (11, 11))
    _, s, _ = cv2.split(cv2.cvtColor(image, cv2.COLOR_RGB2HSV))
    possible = ((filtered > 42) & (filtered < 225) & (nearby > 0.22) & (s < 65)).astype('uint8')
    closed = cv2.morphologyEx(possible, cv2.MORPH_CLOSE, np.ones((3, 7), dtype=np.uint8))
    _, labels, stats, centres = cv2.connectedComponentsWithStats(closed)
    proposals = []
    for i, centre in enumerate(centres[1:], 1):
        left, top, width, height, area = stats[i]
        if not (45 <= width <= 188 and 2 <= height <= 54 and (area >= 60)):
            continue
        yy, xx = np.where(labels == i)
        if width / (height + 0.1) < 2.1:
            continue
        _, _, axes = np.linalg.svd(np.c_[xx, yy] - np.mean(np.c_[xx, yy], axis=0), full_matrices=False)
        axis = axes[0] * np.sign(axes[0, 0])
        x, y = np.array([X0, Y0]) + centre * SCALE
        if not (0.3 < x < 0.56 and -0.15 < y < 0.032 and (abs(axis[1]) < 0.32)):
            continue
        score = abs(width - 128) * 0.1 + abs(y + 0.073) * 30.0 + abs(x - 0.42) * 40.0
        proposals.append((score, np.array([x, y, HANDLE_Z]), axis))
    return (sorted(proposals, key=lambda x: x[0]), image)

def visual_handle(obs, calibration, out, index):
    proposals = []
    for view, cal in calibration.items():
        local, image = handle_detections(obs[view], cal)
        proposals.extend(((quality, centre, axis, view) for quality, centre, axis in local))
    if not proposals:
        return None
    _, centre, axis, view = min(proposals, key=lambda x: x[0])
    return {'centre': centre, 'outward': np.r_[-axis[1], axis[0], 0.0], 'view': view, 'proposals': len(proposals)}

def push(op, calibration, out, index):
    yield from op.wait(12)
    estimate = visual_handle(op.last_obs, calibration, out, index)
    if estimate is None:
        return {'phase': 'handle not visible'}
    centre = estimate['centre']
    outward = estimate['outward']
    lateral = np.array([outward[1], -outward[0], 0.0])
    rotation = op.down_rotation(lateral)
    front = centre + outward * 0.06
    high = np.r_[front[:2], max(op.site()[2, 3], HANDLE_Z + 0.2)]
    op.grip = 1.0
    up_error = (yield from op.go(high, rotation, tol=0.012, limit=120))
    front[2] = HANDLE_Z + op.site()[2, 3] - op.finger_bottom() - 0.017
    error = (yield from op.go(front, rotation, tol=0.01, limit=120)) if up_error < 0.025 else None
    result = {'phase': 'approach failed', 'handle_centre_m': centre.tolist(), 'outward': outward.tolist(), 'visual_source': estimate['view'], 'proposals': estimate['proposals'], 'approach_error_m': error}
    if error is not None and error < 0.018:
        result['phase'] = 'pushed from visible handle'
        target = front.copy()
        for _ in range(165):
            if op.done or op.ik_fail_run >= 8:
                break
            target -= 0.00165 * outward
            yield from op.step(target, rotation)
        if not op.done:
            yield from op.go(op.site()[:3, 3] + 0.055 * outward, rotation, tol=0.012, limit=80)
            yield from op.wait(30)
    return result
CENTER_Z = 0.765

def run_policy(op, calibration, swap=False, detector=None):
    report = {'input': 'two RGB views with fixed calibration, robot kinematics and gripper command'}
    yield from op.wait(12)
    colors = ('orange', 'green')
    provider_order = tuple(reversed(calibration)) if swap else tuple(calibration)
    provider = lambda: order_frames(op.last_obs, calibration, provider_order)
    inferred = shoulder_order(provider(), calibration, colors)
    report['input_swap'] = swap
    if inferred is None:
        return {**report, 'phase': 'shoulder order unresolved'}
    frames = lambda: order_frames(provider(), calibration, inferred)
    report['inferred_reversed'] = inferred != tuple(calibration)
    restrictions = detector(frames(), colors) if detector is not None else None
    if restrictions is not None:
        report['neural_proposals'] = {c: {view: len(b) for view, b in boxes.items()} for c, boxes in restrictions.items()}
    start = {k: stereo_point(frames(), calibration, k, z_min=0.72, z_max=0.85, regions=None if restrictions is None else restrictions[k]) for k in colors}
    report['detection'] = {k: None if v is None else {**v, 'xyz': v['xyz'].tolist()} for k, v in start.items()}
    if not all(start.values()):
        report['phase'] = 'initial vision failed'
        return report
    source, base = [np.r_[start[k]['xyz'][:2], CENTER_Z] for k in ('orange', 'green')]
    closing = np.array([0.0, 1.0, 0.0])
    rotation = op.down_rotation(closing)
    yield from op.go(source + [0, 0, 0.15], rotation, tol=0.01, limit=120)
    finger_offset = op.site()[2, 3] - op.finger_bottom()
    pick = source + [0.0, 0.0, finger_offset - 0.006]
    error = (yield from op.go(pick, rotation, tol=0.005, limit=100))
    if error > 0.013:
        report['phase'] = 'approach failed'
        return report
    op.grip = 1.0
    yield from op.wait(10, rotation)
    actual_pick = op.site()[:3, 3].copy()
    yield from op.go(pick + [0, 0, 0.095], rotation, tol=0.008, limit=115)
    held_prior = source + op.site()[:3, 3] - actual_pick
    held = stereo_point(frames(), calibration, 'orange', z_min=0.793, z_max=0.95, near=held_prior)
    if held is None and detector is not None:
        held = observed_near_tool(frames(), calibration, 'orange', held_prior)
    elif held is None and held_prior[2] > CENTER_Z + .05 and .25 < op.measured_grip < .85:
        # JPEG can erase the far face between the fingers. Require an orange
        # ray within half a block width of the lifted, kinematic prediction.
        visible = observed_near_tool(frames(), calibration, 'orange', held_prior)
        if visible is not None and visible['tool_prior_gap_m'] < .015:
            held = visible
    report['held_detection'] = None if held is None else {**held, 'xyz': held['xyz'].tolist()}
    if held is None:
        report['phase'] = 'no carried object visible'
        return report
    tool = op.site()[:3, 3].copy()
    offset = tool - held['xyz']
    offset[2] = finger_offset - 0.006
    above = np.r_[base[:2] + offset[:2], tool[2]]
    yield from op.go(above, rotation, tol=0.008, limit=120)
    updated = stereo_point(frames(), calibration, 'orange', z_min=0.79, z_max=0.95, near=base + [0, 0, 0.09])
    if updated is not None:
        tool = op.site()[:3, 3].copy()
        above = np.r_[tool[:2] + base[:2] - updated['xyz'][:2], tool[2]]
    placement = np.r_[above[:2], CENTER_Z + 0.03 + 0.004 + offset[2]]
    yield from op.go(placement, rotation, tol=0.006, limit=120)
    op.grip = 0.0
    yield from op.wait(15, rotation)
    yield from op.go(op.site()[:3, 3] + [0, 0, 0.11], rotation, tol=0.01, limit=85)
    yield from op.wait(33)
    report['phase'] = 'released'
    return report
TABLE = 0.75
DELTA = np.array([0.12, 0.0, 0.0])

def move_policy(op, calibration, color, swap=False):
    yield from op.wait(12)
    given_order = tuple(reversed(calibration)) if swap else tuple(calibration)
    provider = lambda: order_frames(op.last_obs, calibration, given_order)
    order = shoulder_order(provider(), calibration, (color,))
    if order is None:
        return {'phase': 'shoulder order unresolved', 'input_swap': swap}
    frames = lambda: order_frames(provider(), calibration, order)
    estimate = stereo_point(frames(), calibration, color, z_min=0.743, z_max=0.85)
    if estimate is None:
        return {'phase': 'initial detection failed'}
    pos = estimate['xyz']
    source = pos.copy()
    goal = source + DELTA
    report = {'source_camera_m': source.tolist(), 'goal_camera_m': goal.tolist(), 'input_swap': swap, 'inferred_reversed': order != tuple(calibration)}
    direction = np.array([0.0, 0.0, -1.0])
    if color == 'blue':
        arm = op.world_from_armbase()[:3, 3]
        radial = np.r_[source[:2] - arm[:2], 0.0]
        across = np.cross([0.0, 0.0, 1.0], radial)
        across /= np.linalg.norm(across)
        if across[1] * radial[1] < 0:
            across *= -1
        closing = np.cross([0.0, 0.0, 1.0], across)
        rotation = Rotation.from_rotvec(-closing * np.pi / 4).as_matrix() @ op.down_rotation(closing)
        direction = rotation[:, 2]
        tip = np.r_[source[:2], TABLE + 0.024]
    else:
        rotation = op.down_rotation(np.array([0.0, 1.0, 0.0]))
        tip = np.r_[source[:2], TABLE + 0.015]
    yield from op.go(tip - 0.15 * direction + [0.0, 0.0, 0.05], rotation, tol=0.012, limit=120)
    finger_depth = (op.site()[2, 3] - op.finger_bottom()) / max(0.45, abs(direction[2]))
    pick = tip - direction * max(0.015, finger_depth - (0.003 if color == 'blue' else 0.006))
    error = (yield from op.go(pick, rotation, tol=0.006, limit=110))
    if error > 0.017:
        return {**report, 'phase': 'approach failed'}
    op.grip = 1.0
    yield from op.wait(16, rotation)
    yield from op.go(pick + [0, 0, 0.065], rotation, tol=0.009, limit=120)
    lift = stereo_point(frames(), calibration, color, z_min=0.783, z_max=0.96, near=source + [0, 0, 0.059])
    if lift is None:
        return {**report, 'phase': 'lift invisible'}
    tool = op.site()[:3, 3].copy()
    offset = tool - lift['xyz']
    place = np.r_[goal[:2] + offset[:2], tool[2]]
    yield from op.go(place, rotation, tol=0.008, limit=130)
    held = stereo_point(frames(), calibration, color, z_min=0.783, z_max=0.96, near=goal + [0, 0, 0.06])
    if held is None:
        return {**report, 'phase': 'carry invisible'}
    correction = np.r_[goal[:2] - held['xyz'][:2], 0.0]
    correction = np.clip(correction, -0.016, 0.016)
    drop = min(0.065, max(0.026, held['xyz'][2] - source[2] - 0.004))
    yield from op.go(op.site()[:3, 3] + correction - [0, 0, drop], rotation, tol=0.006, limit=115)
    op.grip = 0.0
    yield from op.wait(16, rotation)
    yield from op.go(op.site()[:3, 3] - 0.08 * direction + [0.0, 0.0, 0.035], rotation, limit=85)
    yield from op.wait(24)
    return {**report, 'phase': 'released', 'camera_lift_m': float(lift['xyz'][2] - source[2])}
CUBE_Z = 0.7725
DRAWER_FLOOR_Z = 1.028
CUBE_HALF_Z = 0.0225

def wrist_verify(op, mount, settings, handle, goal, rotation, color='red'):
    centre, outward = (handle['centre'], handle['outward'])
    side = np.array([outward[1], -outward[0], 0.0])
    margin = settings['minimum_interior_margin_m']
    for across, front in settings['viewpoints']:
        peek = np.r_[goal[:2], settings['tcp_z_m']]
        peek += across * side + front * outward
        error = (yield from op.go(peek, rotation, tol=0.009, limit=105))
        if error > 0.025:
            continue
        yield from op.wait(settings['wait_steps'], rotation)
        confirmed = []
        for _ in range(2):
            yield from op.wait(2, rotation)
            rgb = op.last_obs['wrist_camera']
            calibration = {'camera_to_world': op.site() @ mount[0], 'vertical_fov_deg': mount[1]}
            expected = project(np.r_[goal[:2], DRAWER_FLOOR_Z + CUBE_HALF_Z][None, :], rgb, calibration)[0]
            good_pixels = []
            for (x, y), area in image_candidates(rgb, color):
                distance = float(np.linalg.norm(np.array([x, y]) - expected))
                if area >= settings['confirm_min_red_pixels'] and distance <= settings['maximum_pixel_projection_error']:
                    good_pixels.append(area)
            for origin, ray, area in rays(rgb, calibration, color):
                if abs(ray[2]) < 0.1 or area not in good_pixels:
                    continue
                distance = (DRAWER_FLOOR_Z + CUBE_HALF_Z - origin[2]) / ray[2]
                point = origin + distance * ray
                offset = point - centre
                if distance > 0 and np.linalg.norm(point[:2] - goal[:2]) < settings['camera_bootstrap_radius_m'] and (abs(offset @ side) < 0.125 - margin) and (-0.195 + margin < offset @ outward < -0.025 - margin):
                    confirmed.append((point, area))
                    break
        if len(confirmed) == 2 and np.linalg.norm(confirmed[0][0] - confirmed[1][0]) < 0.02:
            return {'xyz': np.mean([p for p, a in confirmed], axis=0), 'view': 'wrist_camera', 'pixels': min((a for p, a in confirmed)), 'peek_m': peek.tolist()}
    return None

def carry_and_close(op, calib, out, index, mount=None, settings=None, color='red'):
    yield from op.wait(12)
    handle = visual_handle(op.last_obs, calib, out, index)
    cube = stereo_point(op.last_obs, calib, color, z_min=0.744, z_max=0.825)
    if cube is None:
        cube = locate_on_plane(op.last_obs, calib, color, CUBE_Z, ((0.29, 0.49), (0.07, 0.34)))
    if handle is None or cube is None:
        return {'phase': 'initial perception failed', 'handle_visible': handle is not None, 'cube_visible': cube is not None}
    outward = handle['outward']
    side = np.array([outward[1], -outward[0], 0.0])
    rotation = op.down_rotation(side)
    source = np.r_[cube['xyz'][:2], CUBE_Z]
    goal = handle['centre'] - 0.087 * outward
    target_z = DRAWER_FLOOR_Z + CUBE_HALF_Z
    reported = {'cube_m': source.tolist(), 'target_m': np.r_[goal[:2], target_z].tolist()}
    yield from op.go(source + [0, 0, 0.24], rotation, tol=0.009, limit=130)
    offset_z = op.site()[2, 3] - op.finger_bottom() - 0.017
    pick = source + [0, 0, offset_z]
    error = (yield from op.go(pick, rotation, tol=0.006, limit=115))
    if error > 0.014:
        return {**reported, 'phase': 'cube approach failed'}
    op.grip = 1.0
    yield from op.wait(16, rotation)
    yield from op.go(np.r_[source[:2], 1.195 + offset_z], rotation, tol=0.009, limit=155)
    held = stereo_point(op.last_obs, calib, color, z_min=1.1, z_max=1.3, near=source + [0, 0, 0.42])
    if held is None:
        held = observed_near_tool(op.last_obs, calib, color, np.r_[source[:2], op.site()[2, 3] - offset_z])
    if held is None:
        return {**reported, 'phase': 'cube lift not visible'}
    gripper_offset = op.site()[:3, 3] - held['xyz']
    above = np.r_[goal[:2] + gripper_offset[:2], op.site()[2, 3]]
    yield from op.go(above, rotation, tol=0.007, limit=140)
    held = stereo_point(op.last_obs, calib, color, z_min=1.1, z_max=1.3, near=np.r_[goal[:2], 1.195])
    if held is None:
        held = observed_near_tool(op.last_obs, calib, color, np.r_[goal[:2], op.site()[2, 3] - offset_z])
    if held is None:
        return {**reported, 'phase': 'cube transfer not visible'}
    tool = op.site()[:3, 3]
    correction = np.clip(goal[:2] - held['xyz'][:2], -0.018, 0.018)
    release_z = tool[2] + target_z + 0.01 - held['xyz'][2]
    yield from op.go(np.r_[tool[:2] + correction, release_z], rotation, tol=0.006, limit=120)
    op.grip = 0.0
    yield from op.wait(18, rotation)
    yield from op.go(op.site()[:3, 3] + [0, 0, 0.11], rotation, tol=0.01, limit=95)
    yield from op.wait(12)
    inserted = stereo_point(op.last_obs, calib, color, z_min=1.018, z_max=1.115, near=np.r_[goal[:2], target_z])
    if inserted is None:
        inserted = observed_near_tool(op.last_obs, calib, color, np.r_[goal[:2], target_z])
    if inserted is None or np.linalg.norm(inserted['xyz'][:2] - goal[:2]) > 0.045:
        inserted = (yield from wrist_verify(op, mount, settings, handle, goal, rotation, color)) if mount is not None else None
        if inserted is None:
            return {**reported, 'phase': 'could not confirm insertion from RGB'}
    pushed = (yield from push(op, calib, out, f'{index}-close'))
    reported['cube_before_close_m'] = inserted['xyz'].tolist()
    reported['insertion_view'] = inserted.get('view', 'shoulder RGB')
    return {**reported, **pushed}

def execute(op, cal, index):
    yield from op.wait(12)
    provider = tuple(reversed(cal)) if index == 2 else tuple(cal)
    raw = lambda: order_frames(op.last_obs, cal, provider)
    order = shoulder_order(raw(), cal, ('yellow', 'red'))
    report = {'input_swap': index == 2}
    if order is None:
        return {**report, 'phase': 'visual geometry unresolved'}
    frames = lambda: order_frames(raw(), cal, order)
    toy = stereo_point(frames(), cal, 'yellow', z_min=0.744, z_max=0.815)
    plate = stereo_point(frames(), cal, 'red', z_min=0.735, z_max=0.812)
    if not toy or not plate:
        return {**report, 'phase': 'toy or plate not visible'}
    source = np.r_[toy['xyz'][:2], TABLE + 0.017]
    goal = np.r_[plate['xyz'][:2], TABLE + 0.024]
    rotation = op.down_rotation(np.array([0.0, 1.0, 0.0]))
    yield from op.go(source + [0, 0, 0.15], rotation, tol=0.01, limit=120)
    depth = op.site()[2, 3] - op.finger_bottom() - 0.006
    pick = source + [0, 0, depth]
    err = (yield from op.go(pick, rotation, tol=0.006, limit=100))
    report.update(toy_m=source.tolist(), plate_m=goal.tolist())
    if err > 0.014:
        return {**report, 'phase': 'approach failed'}
    op.grip = 1.0
    yield from op.wait(14, rotation)
    pre_lift = op.site()[:3, 3].copy()
    yield from op.go(pick + [0, 0, 0.075], rotation, tol=0.009, limit=120)
    pose = op.site()[:3, 3]
    prediction = source + pose - pre_lift
    held = stereo_point(frames(), cal, 'yellow', z_min=0.8, z_max=0.91, near=prediction)
    if held is None:
        held = observed_near_tool(frames(), cal, 'yellow', prediction)
    if held is None:
        return {**report, 'phase': 'lift not visually confirmed'}
    offset = pose - held['xyz']
    above = np.r_[goal[:2] + offset[:2], pose[2]]
    yield from op.go(above, rotation, tol=0.008, limit=120)
    place = np.r_[above[:2], goal[2] + depth + 0.005]
    yield from op.go(place, rotation, tol=0.006, limit=120)
    op.grip = 0.0
    yield from op.wait(16, rotation)
    yield from op.go(op.site()[:3, 3] + [0, 0, 0.095], rotation, tol=0.009, limit=90)
    yield from op.wait(26)
    return {**report, 'phase': 'released'}
