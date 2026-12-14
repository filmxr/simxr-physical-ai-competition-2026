import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from lab_camera_policy import COLOR_RANGES, observed_near_tool, order_frames, rays, shoulder_order, stereo_point
from lab_skills import project
from lab_skills_extra import HALF, RIM_Z as BASKET_RIM_Z, locate, projected_rims
RIM_Z = 0.833

def axis_from_handle(handle, frames, cal, angles_deg=None, channel=0):
    angles = np.deg2rad(np.arange(104, 170, 2) if angles_deg is None else angles_deg)
    axes = np.c_[np.cos(angles), np.sin(angles), np.zeros_like(angles)]
    coords = np.array([-0.04, -0.028, -0.016, 0.0, 0.016, 0.028, 0.04])
    samples = handle + axes[:, None, :] * coords[None, :, None]
    samples[:, :, 2] = 0.769
    score = np.zeros(len(angles))
    for name, cfg in cal.items():
        rgb = frames[name]
        uv = np.rint(project(samples.reshape(-1, 3), rgb, cfg)).astype(int)
        x = np.clip(uv[:, 0], 0, rgb.shape[1] - 1)
        y = np.clip(uv[:, 1], 0, rgb.shape[0] - 1)
        pixels = rgb[y, x].astype(float)
        opponent = np.delete(pixels, channel, axis=1).max(axis=1)
        score += (pixels[:, channel] - opponent).reshape(len(axes), -1).mean(axis=1)
    return axes[int(np.argmax(score))]

def cup_rim(rgb_views, cal, initial):
    offsets = np.arange(-0.028, 0.029, 0.004)
    grid = np.stack(np.meshgrid(offsets, offsets, indexing='ij'), -1).reshape(-1, 2)
    centres = initial[:2] + grid
    angles = np.linspace(0.0, 2 * np.pi, 40, endpoint=False)
    directions = np.c_[np.cos(angles), np.sin(angles)]
    support = np.zeros(len(centres))
    for scale, sign in ((0.035, 1.0), (0.054, -0.7)):
        positions = centres[:, None, :] + directions[None, :, :] * scale
        world = np.concatenate((positions, np.full((*positions.shape[:2], 1), RIM_Z)), axis=-1)
        for name, cfg in cal.items():
            rgb = rgb_views[name]
            uv = np.rint(project(world.reshape(-1, 3), rgb, cfg)).astype(int)
            x = np.clip(uv[:, 0], 0, rgb.shape[1] - 1)
            y = np.clip(uv[:, 1], 0, rgb.shape[0] - 1)
            values = rgb[y, x].astype(float)
            blue = values[:, 2] - values[:, :2].max(axis=1)
            support += sign * np.clip(blue, 0, 100).reshape(len(centres), -1).mean(axis=1)
    return centres[np.argmax(support - 15.0 * np.linalg.norm(grid, axis=1))]
LIP_Z = 0.83

def grid_xy(radius, step):
    offsets = np.arange(-radius, radius + step / 2, step)
    return np.stack(np.meshgrid(offsets, offsets), -1).reshape(-1, 2)

def sample(image, uv):
    shape = uv.shape[:-1]
    points = uv.reshape(-1, 2).astype(np.float32)
    points = points.reshape(shape[0], -1, 2)
    return cv2.remap(image, points, None, cv2.INTER_LINEAR).reshape(shape)

def locate_lip(views, cal, seed):
    """Fit the far silhouette. The near wall stays blue outside the rim."""
    theta = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    circle = np.c_[np.cos(theta), np.sin(theta)]
    centres = seed + grid_xy(0.03, 0.002)
    scores = []
    for name, cfg in cal.items():
        rgb = views[name]
        away = seed - np.asarray(cfg['camera_to_world'])[:2, 3]
        arc = circle[circle @ away > 0.1 * np.linalg.norm(away)]
        if len(arc) < 12:
            return (None, {'reason': 'poor lip viewing angle'})
        values = rgb.astype(np.float32)
        blue = np.clip((values[:, :, 2] - values[:, :, :2].max(2) - 10) / 65, 0, 1)

        def ring(radius):
            xy = centres[:, None, :] + radius * arc
            world = np.c_[xy.reshape(-1, 2), np.full(xy.size // 2, LIP_Z)]
            uv = project(world, rgb, cfg).reshape(xy.shape)
            return sample(blue, uv)
        scores.append((ring(0.035) - ring(0.047)).mean(1))
    a, b = scores
    joint = 0.5 * (a + b) + 0.25 * np.minimum(a, b)
    best = int(joint.argmax())
    gap = float(np.linalg.norm(centres[a.argmax()] - centres[b.argmax()]))
    info = {'contrast': [float(a[best]), float(b[best])], 'view_gap_m': gap}
    if min(info['contrast']) < 0.18 or gap > 0.02 or np.max(abs(centres[best] - seed)) >= 0.03:
        from lab_cup_rim import locate_rim
        return locate_rim(views,cal,seed)
    return (centres[best], info)

def place_knife(op, frames, cal, receiver, quality, rotation, handle_site, blade_site, _strip_site, axis):
    rim = np.r_[receiver, LIP_Z]
    measurements = []
    report = {'rim': rim.tolist(), 'lip': quality, 'axis': axis.tolist(), 'lift_retained': True, 'checks': measurements, 'released': False}

    def observe_lip(stage):
        lip, metrics = locate_lip(frames(), cal, rim[:2])
        record = {'stage': stage, 'step': int(op.steps), 'lip': metrics}
        measurements.append(record)
        if lip is None:
            return False
        shift = float(np.linalg.norm(lip - rim[:2]))
        record['lip_shift_m'] = shift
        if shift <= 0.007:
            rim[:2] += 0.35 * (lip - rim[:2])
        return shift > 0.014
    site = op.site()
    expected = site[:3, 3] + rotation @ handle_site
    seen = stereo_point(frames(), cal, 'red', z_min=0.84, z_max=1.19, near=expected)
    if seen is None:
        seen = observed_near_tool(frames(), cal, 'red', expected)
    error = None if seen is None else float(np.linalg.norm(seen['xyz'] - expected))
    if error is not None and error <= 0.034 and (seen.get('stereo_gap_m', 0) <= 0.018):
        handle_site = handle_site + 0.45 * (rotation.T @ (seen['xyz'] - expected))
    stereo_gap = None if seen is None else seen.get('stereo_gap_m')
    precise = bool(error is not None and error <= 0.008 and (stereo_gap is not None) and (stereo_gap <= 0.016))
    measurements.append({'stage': 'tilted', 'step': int(op.steps), 'handle_error_m': error, 'stereo_gap_m': stereo_gap})
    if observe_lip('before transfer'):
        return {**report, 'phase': 'receiver moved before transfer'}
    center_margin = np.zeros(2)
    if precise:
        pitch_axis = np.cross(axis, [0.0, 0.0, -1.0])
        pitch_axis /= np.linalg.norm(pitch_axis)
        supported = Rotation.from_rotvec(-np.deg2rad(17.0) * pitch_axis).as_matrix() @ rotation
        here = op.site()[:3, 3].copy()
        if (yield from op.go(here, supported, tol=0.005, limit=30)) > 0.01:
            return {**report, 'phase': 'supported approach not reachable'}
        yield from op.wait(12, supported)
        rotation = op.site()[:3, :3].copy()
        blade_xy = (rotation @ blade_site)[:2]
        center_margin = 0.004 * blade_xy / max(1e-08, np.linalg.norm(blade_xy))
    from lab_cup_rim import transfer_azimuth
    degrees=transfer_azimuth(op,rotation,rim,handle_site+blade_site)
    if degrees:
        initial_rotation=rotation.copy()
        origin=op.site()[:3,3].copy()
        middle=origin.copy()
        middle[:2]=.55*origin[:2]+.45*rim[:2]
        for fraction in np.linspace(.08,1.,14):
            adjusted=Rotation.from_euler("z",fraction*degrees,degrees=True).as_matrix()@initial_rotation
            yield from op.go(origin+fraction*(middle-origin),adjusted,tol=.005,limit=35)
            yield from op.wait(3,adjusted)
        rotation=op.site()[:3,:3].copy()
        if precise:
            blade_xy=(rotation@blade_site)[:2]
            center_margin=.004*blade_xy/max(1e-8,np.linalg.norm(blade_xy))
    report["transfer_yaw_degrees"]=degrees
    tip_offset = rotation @ (handle_site + blade_site)
    above = rim + np.r_[center_margin, 0.0] - tip_offset + [0.0, 0.0, 0.062]
    if (yield from op.go(above, rotation, tol=0.005, limit=130)) > 0.013:
        return {**report, 'phase': 'transfer unreachable'}
    if observe_lip('above'):
        return {**report, 'phase': 'receiver moved during transfer'}
    site=op.site()
    prediction=site[:3,3]+site[:3,:3]@handle_site
    seen=stereo_point(frames(),cal,"red",z_min=.84,z_max=1.19,near=prediction)
    precise=bool(precise and seen is not None and seen["stereo_gap_m"]<=.016
                 and np.linalg.norm(seen["xyz"]-prediction)<=.008)
    if seen is None:
        seen=observed_near_tool(frames(),cal,"red",prediction)
    if seen is not None and np.linalg.norm(seen["xyz"]-prediction)<.023:
        handle_site+=.65*site[:3,:3].T@(seen["xyz"]-prediction)
    rotation=site[:3,:3].copy()
    tip_offset=rotation@(handle_site+blade_site)
    previous = op.site()[:3, 3].copy()
    # Keep the coarse approach vertical and seat the object before opening.
    # Limit descent to leave clearance above the table in either branch.
    heights = (.042, .025, .009, -.007, -.021, -.034, -.044) if precise else (
        .042, .027, .015, .008, -.003, -.012, -.018, -.026, -.034, -.040)
    report['release_height_m'] = heights[-1]
    report['two_camera_pose_agreement'] = precise
    for height in heights:
        # Only extend the coarse descent while the rim is stationary
        # and visible. Otherwise retain the last verified release pose.
        if not precise and height < -.018:
            shift = measurements[-1].get("lip_shift_m")
            if shift is None or shift > .005:
                report["release_height_m"] = previous[2] + tip_offset[2] - rim[2]
                break
        target = rim + np.r_[center_margin, height] - tip_offset
        if (yield from op.go(target, rotation, tol=0.0038, limit=95)) > 0.009:
            return {**report, 'phase': 'low release pose unreachable'}
        if observe_lip(f'descent {height:.3f}'):
            yield from op.go(previous, rotation, tol=0.008, limit=70)
            return {**report, 'phase': 'receiver moved on approach'}
        previous = op.site()[:3, 3].copy()
    yield from op.wait(6, rotation)
    if observe_lip('settled'):
        return {**report, 'phase': 'receiver moved before opening'}
    for opening in (.78,.68,.54,.30):
        op.grip=opening
        yield from op.wait(3,rotation)
    op.grip = 0.0
    yield from op.wait(17, rotation)
    yield from op.go(op.site()[:3, 3] + [0.0, 0.0, 0.11], rotation, tol=0.01, limit=105)
    yield from op.wait(22)
    report['rim'] = rim.tolist()
    return {**report, 'phase': 'released with low supported placement', 'released': True}

def knife_in_cup(op, cal, index, spoon=False):
    yield from op.wait(12)
    feed = list(cal)
    if index in (2, 5, 8):
        feed.reverse()
    raw = lambda: order_frames(op.last_obs, cal, feed)
    order = shoulder_order(raw(), cal, ('red', 'blue'))
    if order is None:
        return {'phase': 'camera order or objects unresolved'}
    frames = lambda: order_frames(raw(), cal, order)
    handle = stereo_point(frames(), cal, 'red', z_min=0.742, z_max=0.791)
    cup = stereo_point(frames(), cal, 'blue', z_min=0.753, z_max=0.85)
    if handle is None or cup is None:
        return {'phase': 'knife handle or receiver not visible'}
    if spoon:
        receiver = cup_rim(frames(), cal, cup['xyz'])
    else:
        receiver, quality = locate_lip(frames(), cal, cup['xyz'][:2])
        if receiver is None or cup['stereo_gap_m'] > 0.022:
            return {'phase': 'initial lip unresolved', 'lip': quality}
    from lab_cup_rim import handle_axis
    axis = handle_axis(handle['xyz'], frames(), cal)
    source = handle['xyz'] + (-0.016 if spoon else 0.02) * axis
    source[2] = 0.752 if spoon else 0.757
    rotation = op.down_rotation(np.cross([0.0, 0.0, 1.0], axis))
    yield from op.go(source + [0.0, 0.0, 0.17], rotation, tol=0.009, limit=120)
    depth = op.site()[2, 3] - op.finger_bottom()
    pick = source + [0.0, 0.0, depth]
    if (yield from op.go(pick, rotation, tol=0.005, limit=115)) > 0.013:
        return {'phase': 'handle unreachable', 'source': source.tolist()}
    op.grip = 1.0
    yield from op.wait(20, rotation)
    grasp = op.site()[:3, 3].copy()
    yield from op.go(pick + [0.0, 0.0, 0.18], rotation, tol=0.009, limit=130)
    prediction = handle['xyz'] + op.site()[:3, 3] - grasp
    retained = stereo_point(frames(), cal, 'red', z_min=0.85, z_max=1.03, near=prediction)
    if retained is None:
        retained = observed_near_tool(frames(), cal, 'red', prediction)
    if retained is None:
        return {'phase': 'red handle not retained', 'lift_retained': False}
    site = op.site()
    handle_site = site[:3, :3].T @ (retained['xyz'] - site[:3, 3])
    blade_site = site[:3, :3].T @ ((0.097 if spoon else 0.16) * axis)
    pitch = np.cross(axis, [0.0, 0.0, -1.0])
    start_rotation = site[:3, :3]
    for angle in np.linspace(0, np.deg2rad(82 if spoon else 86), 17)[1:]:
        tilted = Rotation.from_rotvec(pitch * angle).as_matrix() @ start_rotation
        yield from op.go(site[:3, 3], tilted, tol=0.004, limit=3)
        yield from op.wait(4, tilted)
    turned = op.site()
    rotation = turned[:3, :3].copy()
    if not spoon:
        strip_site = start_rotation.T @ np.array([0.0, 0.0, -0.004])
        return (yield from place_knife(op, frames, cal, receiver, quality, rotation, handle_site, blade_site, strip_site, axis))
    expected_handle = turned[:3, 3] + rotation @ handle_site
    seen_handle = stereo_point(frames(), cal, 'red', z_min=0.86, z_max=1.13, near=expected_handle)
    if seen_handle is None:
        seen_handle = observed_near_tool(frames(), cal, 'red', expected_handle)
    if seen_handle is not None and np.linalg.norm(seen_handle['xyz'] - expected_handle) < 0.047:
        handle_site = rotation.T @ (seen_handle['xyz'] - turned[:3, 3])
    tip_offset = rotation @ (handle_site + blade_site)
    rim = np.r_[receiver, RIM_Z]
    above = rim - tip_offset + [0.0, 0.0, 0.048]
    if (yield from op.go(above, rotation, tol=0.007, limit=130)) > 0.016:
        return {'phase': 'transfer to rim unreachable'}
    yield from op.go(above - [0.0, 0.0, 0.09], rotation, tol=0.006, limit=120)
    op.grip = 0.0
    yield from op.wait(17, rotation)
    yield from op.go(op.site()[:3, 3] + [0.0, 0.0, 0.11], rotation, tol=0.01, limit=105)
    yield from op.wait(22)
    result = {'phase': 'released over cup', 'rim': rim.tolist(), 'axis': axis.tolist()}
    if not spoon:
        return result
    protruding = stereo_point(frames(), cal, 'red', z_min=0.826, z_max=0.934, near=rim + [0.0, 0.0, 0.045])
    if protruding is None or np.linalg.norm(protruding['xyz'][:2] - rim[:2]) > 0.048:
        return {**result, 'phase': 'spoon handle not verified in cup'}
    red = protruding['xyz']
    rotation = op.down_rotation(np.array([0.0, 1.0, 0.0]))
    yield from op.go(red + [0.0, 0.0, 0.15], rotation, tol=0.009, limit=120)
    reach = op.site()[2, 3] - op.finger_bottom() - 0.003
    pickup = red + [0.0, 0.0, reach]
    if (yield from op.go(pickup, rotation, tol=0.006, limit=120)) > 0.016:
        return {**result, 'phase': 'second spoon grasp unreachable'}
    op.grip = 1.0
    yield from op.wait(22, rotation)
    yield from op.go(pickup + [0.0, 0.0, 0.127], rotation, tol=0.008, limit=130)
    lifted = op.site()[:3, 3]
    prediction = red + lifted - pickup
    second = stereo_point(frames(), cal, 'red', z_min=0.93, z_max=1.15, near=prediction)
    if second is None:
        second = observed_near_tool(frames(), cal, 'red', prediction)
    if second is None:
        return {**result, 'phase': 'second spoon lift not verified'}
    table_xy = receiver + [-0.045, -0.165]
    offset = lifted - second['xyz']
    place = np.r_[table_xy + offset[:2], lifted[2]]
    yield from op.go(place, rotation, tol=0.009, limit=130)
    yield from op.go(np.r_[place[:2], 0.835 + offset[2]], rotation, tol=0.007, limit=115)
    op.grip = 0.0
    yield from op.wait(16, rotation)
    yield from op.go(op.site()[:3, 3] + [0.0, 0.0, 0.105], rotation, tol=0.01, limit=100)
    return {**result, 'phase': 'spoon placed on table', 'confirmed_cup_then_table': True}
