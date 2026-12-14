import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from lab_camera_policy import COLOR_RANGES, observed_near_tool, order_frames, rays, shoulder_order, stereo_point
from lab_skills import project
from lab_skills_extra import HALF, RIM_Z as BASKET_RIM_Z, locate, projected_rims
from itertools import product
HALF_RIM = np.array([0.114, 0.153])
HALF_FLOOR = np.array([0.084, 0.116])
TABLE = 0.75
FLOOR = 0.756
RIM = 0.911
CUBE_EDGE = 0.03
UP = np.array([0.0, 0.0, 1.0])
TOP = FLOOR + CUBE_EDGE
SIGNS = np.array(list(product((-1.0, 1.0), repeat=2)))

class Stop(Exception):
    """Fail closed at the current waypoint."""

def require(ok, reason):
    if not ok:
        raise Stop(reason)

def axes(yaw):
    return Rotation.from_euler('z', yaw).as_matrix()[:2, :2]

def silhouette(rim, rgb, cfg):
    xy = np.vstack([SIGNS * (HALF_RIM + 0.002), SIGNS * [HALF_FLOOR[0] + 0.003, HALF_RIM[1]], SIGNS * [HALF_RIM[0], HALF_FLOOR[1] + 0.003]])
    world = np.c_[xy @ axes(rim[2]).T + rim[:2], np.repeat([RIM, TABLE], [4, 8])]
    uv = project(world, rgb, cfg)
    hull = cv2.convexHull(uv.astype(np.float32)).reshape(-1, 2)
    segments = np.roll(hull, -1, axis=0) - hull
    ends = np.cumsum(np.linalg.norm(segments, axis=1))
    s = (np.arange(100) + 0.5) * ends[-1] / 100
    i = np.searchsorted(ends, s)
    length = np.diff(np.r_[0.0, ends])[i]
    edge = hull[i] + segments[i] * (1 + (s - ends[i]) / length)[:, None]
    centre = uv.mean(axis=0)
    return (edge, centre + 0.83 * (edge - centre))

def dark_maps(rgb):
    black = (cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) < 52).astype(np.uint8)
    boundary = cv2.morphologyEx(black, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    return (black, cv2.distanceTransform(1 - boundary, cv2.DIST_L2, 3))

def support(samples, maps):
    black, dist = maps
    edge, interior = samples
    h, w = black.shape
    x, y = np.rint(edge).astype(int).T
    a, b = np.rint(interior).astype(int).T
    valid = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    error = np.where(valid, dist[y.clip(0, h - 1), x.clip(0, w - 1)], 10.0)
    filled = valid & (black[b.clip(0, h - 1), a.clip(0, w - 1)] > 0)
    return (np.minimum(error, 8.0).mean() + 5 * (1 - filled.mean()), ((error <= 2) & filled).mean())

def fit_basket(obs, cal, log):
    if np.asarray(next(iter(cal.values()))['camera_to_world'])[2,2] > -.35:
        from lab_basket_geometry import fit_transfer_basket
        return fit_transfer_basket(obs,cal,log)
    views = [(obs[name], cfg, dark_maps(obs[name])) for name, cfg in cal.items()]
    best = np.array([0.525, -0.06, 0.0])
    for dx, dy, da in ((0.018, 0.018, 6), (0.004, 0.004, 2), (0.0015, 0.0015, 0.6)):
        radius = (6, 6, 4) if dx == 0.018 else (3, 3, 3)
        grid = product(*(range(-n, n + 1) for n in radius))
        candidates = best + np.array(list(grid)) * [dx, dy, np.deg2rad(da)]

        def score(pose):
            return sum((support(silhouette(pose, rgb, cfg), maps)[0] for rgb, cfg, maps in views))
        best = min(candidates, key=score)
    refs = [silhouette(best, rgb, cfg) for rgb, cfg, _ in views]
    evidence = [support(ref, maps) for ref, (_, _, maps) in zip(refs, views)]
    log.update(rim_xy_yaw=best, shoulder_loss_support=evidence)
    require(all((cost < 3.2 and fraction >= 0.56 for cost, fraction in evidence)), 'weak exterior silhouette')
    return (best, refs)

def blue(rgb):
    return cv2.inRange(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV), (94, 75, 32), (138, 255, 255))

def wrist_top(rgb, cfg, rim, view, floor_half):
    """Rectify blue pixels at the die top plane, at 1 mm per pixel."""
    corners = SIGNS * [110.0, 140.0]
    world = np.c_[rim[:2] + corners / 1000, np.full(4, TOP)]
    uv = project(world, rgb, cfg)
    centre = np.array([110.0, 140.0])
    H = cv2.getPerspectiveTransform(uv.astype('f'), (corners + centre).astype('f'))
    mask = cv2.warpPerspective(blue(rgb), H, (221, 281))
    mask = cv2.threshold(mask, 119, 255, cv2.THRESH_BINARY)[1]
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    hits = []
    for c in contours:
        (x, y), size, _ = cv2.minAreaRect(c)
        local = (np.array([x, y]) - centre) / 1000
        if min(size) >= 21 and max(size) <= 48 and (cv2.contourArea(c) >= 480) and np.all(abs(local @ axes(rim[2])) < floor_half - 0.009):
            hits.append((local, size))
    view['candidates'] = hits
    return mask if len(hits) == 1 else None

def fuse(first, second, rim, floor_half):
    common = cv2.bitwise_and(first, second)
    contours = cv2.findContours(common, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    centre, size, angle = cv2.minAreaRect(contour)
    if min(size) < 24 or max(size) > 39 or cv2.contourArea(contour) < 635:
        return None
    best = None
    offsets = np.array(list(product(range(-5, 6), repeat=2)))
    centres = np.array(centre) + offsets
    line = np.linspace(-12, 12, 17)
    for yaw in np.deg2rad(angle + np.arange(-12, 13, 2)):
        side = np.array([[d, t] for d in (13, 17) for t in line])
        ring = np.stack([side @ axes(yaw + i * np.pi / 2).T for i in range(4)])
        x, y = np.rint(centres[:, None, None] + ring).astype(int).transpose(3, 0, 1, 2)
        samples = common[y.clip(0, 280), x.clip(0, 220)] / 255.0
        contrast = (samples[:, :, :17] - samples[:, :, 17:]).mean(axis=(1, 2))
        score = contrast - 0.012 * np.linalg.norm(offsets, axis=1) - 0.002 * abs(np.rad2deg(yaw) - angle)
        k = score.argmax()
        if best is None or score[k] > best[0]:
            best = (score[k], centres[k], yaw)
    quality, pixel, yaw = best
    xy = rim[:2] + (pixel - [110, 140]) / 1000
    if quality > 0.46 and np.all(abs((xy - rim[:2]) @ axes(rim[2])) < floor_half - 0.012):
        return (xy, yaw, quality)

def survey(op, mount, rim, log):
    initial = op.site().copy()
    if op.finger_bottom() < RIM + 0.06:
        high = initial[:3, 3] + UP * (RIM + 0.08 - op.finger_bottom())
        yield from op.go(high, initial[:3, :3], tol=0.006, limit=90)
        require(op.finger_bottom() > RIM + 0.06, 'vertical approach blocked')
    rot = op.down_rotation(np.r_[axes(rim[2])[:, 0], 0.0])
    views = log['wrist'] = []
    masks = []
    floor_half=np.asarray(log.get("fitted_floor_half_extents",HALF_FLOOR))
    for delta in ((0.0, 0.0), (0.0, 0.064), (0.0, -0.064), (-0.055, 0.0), (0.055, 0.0)):
        target = np.r_[rim[:2] + axes(rim[2]) @ delta, 1.17]
        error = (yield from op.go(target, rot, tol=0.007, limit=120))
        yield from op.wait(6, rot)
        require(op.finger_bottom() > RIM + 0.045, 'survey too low')
        pose = op.site() @ mount[0]
        view = dict(camera_m=pose[:3, 3], error_m=error)
        views.append(view)
        if error > 0.018:
            continue
        cfg = dict(camera_to_world=pose, vertical_fov_deg=mount[1])
        mask = wrist_top(op.last_obs['wrist_camera'], cfg, rim, view, floor_half)
        if mask is None:
            continue
        for other, previous in masks:
            if np.linalg.norm(previous['camera_m'] - view['camera_m']) < 0.042:
                continue
            if np.linalg.norm(previous['candidates'][0][0] - view['candidates'][0][0]) > 0.009:
                continue
            hit = fuse(other, mask, rim, floor_half)
            if hit is not None:
                xy, yaw, quality = hit
                log.update(die_xy_m=xy, top_z_m=TOP, yaw_rad=yaw, edge_contrast=quality)
                return (xy, yaw)
        masks.append((mask, view))
    raise Stop('no consistent wrist pair')

def margins(rim, xy, jaw, width, geometry):
    """Support against both tapered walls at fingertip and knuckle heights."""
    basis = axes(rim[2])
    half_rim=np.asarray(geometry.get("fitted_half_extents",HALF_RIM))
    half_floor=half_rim*HALF_FLOOR/HALF_RIM
    rim_height=geometry.get("fitted_rim_z",RIM)
    room = half_floor - abs((xy - rim[:2]) @ basis) - 0.003
    along = abs(jaw @ basis)
    across = along[::-1]
    pads = along * (width / 2 + 0.019) + across * 0.016
    palm = along * 0.055 + across * 0.032
    flare = (half_rim-half_floor) * 0.075 / (rim_height-TABLE)
    return np.minimum(room - pads, room + flare - palm)

def plan_pick(rim, xy, yaw, log):
    options = []
    for axis in axes(yaw).T:
        for turn in np.deg2rad([0, -4, 4, -8, 8, -12, 12, -16, 16]):
            jaw = axes(turn) @ axis
            span = CUBE_EDGE * (abs(np.cos(turn)) + abs(np.sin(turn)))
            width = max(0.048, span + 0.012)
            spare = margins(rim, xy, jaw, width, log)
            score = min(spare.min(), 0.012) - 0.018 * abs(turn)
            options.append((score, jaw, span, width, spare))
    _, jaw, span, width, spare = max(options, key=lambda a: a[0])
    log.update(jaw=jaw, span_m=span, approach_width_m=width, wall_reserve_m=spare)
    require(spare.min() >= 0.004, 'no safe vertical corridor')
    return (jaw, span, width)

def lifted_pixels(obs, cal, predicted):
    """Find a visible die face near the projected grasp, constrained to its lift line."""
    hits = {}
    for name, cfg in cal.items():
        rgb = obs[name]
        h, s, v = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
        blue_teal = (s >= 74) & (v >= 30) & (h >= 74) & (h <= 138)
        red = (s >= 115) & (v >= 40) & ((h <= 8) | (h >= 172))
        colored = blue_teal | red
        centre, above, side = project(np.array([predicted, predicted + 0.04 * UP, predicted + [0.03, 0.0, 0.0]]), rgb, cfg)
        dz = (above - centre) / 0.04
        scale = max(np.linalg.norm(dz), np.linalg.norm(side - centre) / 0.03)
        radius = max(4.0, scale * 0.028)
        count, _, stats, centres = cv2.connectedComponentsWithStats(colored.astype(np.uint8))
        choices = []
        for i in range(1, count):
            area = int(stats[i, 4])
            error = centres[i] - centre
            if max(4, 3.5e-05 * scale ** 2) <= area <= 0.0022 * scale ** 2 and np.linalg.norm(error) <= radius and (dz @ dz > 1):
                height = predicted[2] + error @ dz / (dz @ dz)
                if abs(height - predicted[2]) < 0.024:
                    choices.append(dict(uv=centres[i], pixels=area, predicted_uv=centre, z_m=height, error_px=np.linalg.norm(error)))
        if choices:
            hits[name] = min(choices, key=lambda c: c['error_px'])
    return hits

def follows(first, second, *, rim_z):
    for name in first.keys() & second.keys():
        a, b = (first[name], second[name])
        expected = b['predicted_uv'] - a['predicted_uv']
        observed = b['uv'] - a['uv']
        if np.linalg.norm(expected) >= 4 and np.linalg.norm(observed - expected) < 0.43 * np.linalg.norm(expected) and (b['z_m'] > rim_z + 0.055) and (b['z_m'] - a['z_m'] > 0.023):
            return name
    raise Stop('no visible face followed the vertical lift')

def basket_motion(op, cal, mount, mode, log):
    yield from op.wait(12)
    rim, refs = fit_basket(op.last_obs, cal, log)
    rim_z=log.get("fitted_rim_z",RIM)
    if mode == 'rim':
        return 'rim only'
    xy, yaw = (yield from survey(op, mount, rim, log))
    if mode == 'locate':
        return 'localized'
    jaw, span, width = plan_pick(rim, xy, yaw, log)
    rot = op.down_rotation(np.r_[jaw, 0.0])
    if "fitted_rim_z" in log:
        # Keep the original pad alignment. Budget room for the wrist
        # on the arm side of the upper rim separately from the fingers.
        basis = axes(rim[2])
        local = (xy - rim[:2]) @ basis
        # At pinch depth the outer wrist capsule can project 112 mm
        # along the long wall normal. Allow 40 mm for its rim cross-section.
        room = np.asarray(log["fitted_half_extents"])[1] - .152
        excess = abs(local[1]) - room
        correction = -np.sign(local[1]) * max(0., excess) * basis[:, 1]
        # Tilt about the pinch, so the wrist moves inward at rim height.
        distance = np.linalg.norm(correction)
        if distance > .001:
            tilt = min(np.deg2rad(4), distance / (rim_z - TOP))
            axis = np.cross(UP, np.r_[correction / distance, 0.])
            rot = Rotation.from_rotvec(tilt * axis).as_matrix() @ rot
            log["wrist_tilt_rad"] = float(tilt)
    checks = log['checks'] = []

    def check(stage, basket=True):
        tool = op.site()[:3, 3].copy()
        gap = opening(op)
        entry = dict(stage=stage, tool_m=tool, bottom_m=op.finger_bottom(), opening_m=gap)
        checks.append(entry)
        if basket:
            votes = [support(ref, dark_maps(op.last_obs[k]))[1] for ref, k in zip(refs, cal)]
            entry['exterior_support'] = votes
            require(min(votes) > 0.27 and np.mean(votes) > 0.47, 'basket outline lost or shifted')
        return (tool, gap)

    def move(goal, stage, tol=0.003, limit=120):
        error = (yield from op.go(goal, rot, tol=tol, limit=limit))
        yield from op.wait(3, rot)
        require(error <= tol + 0.004 and np.linalg.norm(op.site()[:3, 3] - goal) <= tol + 0.005, stage + ' tracking error')
    op.grip = 1 - width / 0.085
    yield from move(np.r_[xy, max(1.105,rim_z+.20)], 'align', 0.007)
    yield from op.wait(10, rot)
    require(op.finger_bottom() > RIM + 0.03, 'alignment below clearance')
    offset = op.site()[2, 3] - op.finger_bottom()
    for height in (rim_z + 0.026, rim_z - 0.045, TOP + 0.013, FLOOR + 0.01):
        yield from move(np.r_[xy, height + offset], 'vertical entry', 0.0025)
        tool, gap = check('entry')
        reserve = margins(rim, tool[:2], jaw, gap, log)
        checks[-1]['reserve_m'] = reserve
        require(reserve.min() > 0.002, 'measured wall clearance lost')
        require(gap >= span + 0.005 and gap <= 0.066, 'invalid pre-grasp aperture')
        require(np.linalg.norm(tool[:2] - xy) < 0.005, 'entry lateral error')
        offset = tool[2] - op.finger_bottom()
    require(FLOOR + 0.004 < op.finger_bottom() < FLOOR + 0.016, 'pad depth unconfirmed')
    op.grip = 1.0
    yield from op.wait(23, rot)
    grasp, closed = check('pinch')
    require(0.014 <= closed <= 0.047, 'empty or blocked pinch')
    start = np.r_[xy, FLOOR + CUBE_EDGE / 2]

    def retained(stage):
        tool, gap = check(stage)
        require(0.014 <= gap <= 0.047 and abs(gap - closed) < 0.008, 'lost measured pinch')
        return tool
    visible = []
    for rise in (0.026, 0.085, 0.137, max(.188,log.get('fitted_rim_z',RIM)-FLOOR+.025), max(.235,log.get('fitted_rim_z',RIM)-FLOOR+.075)):
        yield from move(grasp + rise * UP, 'vertical lift')
        tool = retained('lift')
        require(np.linalg.norm(tool[:2] - grasp[:2]) <= 0.006, 'lift lateral error')
        if rise >= 0.188:
            predicted = start + tool - grasp
            hits = lifted_pixels(op.last_obs, cal, predicted)
            checks[-1]['face'] = hits
            visible.append(hits)
    log['tracking_camera'] = follows(*visible, rim_z=rim_z)
    require(op.finger_bottom() > rim_z + 0.05 and predicted[2] - CUBE_EDGE / 2 > rim_z + 0.05, 'insufficient rim clearance')
    extent = abs(axes(rim[2])[1]) @ np.asarray(log.get("fitted_half_extents",HALF_RIM))
    destination = np.array([np.clip(rim[0], 0.46, 0.54), max(0.235, rim[1] + extent + 0.125)])
    log['destination_m'] = destination
    goal = np.r_[destination + grasp[:2] - xy, tool[2]]
    for waypoint in np.linspace(tool, goal, 5)[1:]:
        yield from move(waypoint, 'transfer', 0.006)
        actual = retained('transfer')
        require(op.finger_bottom() > rim_z + 0.04, 'transfer sag')
    require(actual[1] > rim[1] + extent + 0.09, 'hand still over basket')
    drop = np.r_[goal[:2], max(TABLE + 0.015 + 0.009 + grasp[2] - start[2], TABLE + 0.009 + actual[2] - op.finger_bottom())]
    yield from move(drop, 'place', 0.004)
    retained('place')
    op.grip = 0.0
    yield from op.wait(18, rot)
    _, gap = check('open', basket=False)
    require(gap > 0.064, 'release aperture unconfirmed')
    yield from move(drop + 0.14 * UP, 'withdraw', 0.007)
    yield from op.wait(12, rot)
    return 'released'

def opening(op):
    return .085 * (1 - op.measured_grip)


def cube_out_of_basket(op, calibration, mount):
    for reverse in (False, True):
        op.reverse_images = reverse
        try:
            fit_basket(op.last_obs, calibration, {})
        except Stop:
            continue
        break
    else:
        return {"phase": "weak exterior silhouette"}
    log = {"reversed": reverse}
    try:
        log["phase"] = yield from basket_motion(op, calibration, mount, "run", log)
    except Stop as stop:
        log["phase"] = str(stop)
    return log
