import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from lab_camera_policy import COLOR_RANGES, observed_near_tool, order_frames, rays, shoulder_order, stereo_point
from lab_skills import project
from lab_skills_extra import HALF, RIM_Z as BASKET_RIM_Z, locate, projected_rims
HEIGHT = {'orange': 0.09, 'blue': 0.08, 'yellow': 0.06}
PALETTE = {'orange': 'blue', 'blue': 'orange', 'yellow': 'purple'}
TABLE = 0.75
UP = np.array([0.0, 0.0, 1.0])
RADIUS = {'yellow': 0.027, 'blue': 0.038, 'orange': 0.049}
ANGLES = np.arange(48) * np.pi / 24
CIRCLE = np.c_[np.cos(ANGLES), np.sin(ANGLES), np.zeros_like(ANGLES)]

class Stop(Exception):
    pass

def rim(frames, cal, color, seed, heights, span=0.016):
    """Adapt cup_rim's projected ring search to several possible lip elevations."""
    offsets = np.arange(-span, span + 0.001, 0.004)
    grid = np.stack(np.meshgrid(offsets, offsets, heights), -1).reshape(-1, 3)
    grid[:, :2] += seed[:2]
    scores = []
    for key, cfg in cal.items():
        rgb = frames[key]
        h, s, v = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
        (lo, hi), sat, val = COLOR_RANGES[PALETTE[color]]
        mask = (h >= lo) & (h <= hi) & (s >= sat) & (v >= val)
        score = np.zeros(len(grid))
        for delta, weight in ((-0.002, 1.0), (0.01, -0.65)):
            xyz = grid[:, None] + (RADIUS[color] + delta) * CIRCLE
            x, y = np.rint(project(xyz.reshape(-1, 3), rgb, cfg)).astype(int).T
            valid = (x >= 0) & (x < h.shape[1]) & (y >= 0) & (y < h.shape[0])
            hits = np.zeros(len(x), bool)
            hits[valid] = mask[y[valid], x[valid]]
            score += weight * hits.reshape(len(grid), -1).mean(axis=1)
        scores.append(score)
    quality = np.mean(scores, axis=0) - 2 * np.linalg.norm(grid[:, :2] - seed[:2], axis=1)
    i = int(quality.argmax())
    if quality[i] < 0.105 or min((row[i] for row in scores)) < 0.02:
        raise Stop(f'{color} rim unresolved')
    return (grid[i], float(quality[i]))

def locate_stack(raw, cal):
    candidates = []
    for order in (tuple(cal), tuple(reversed(cal))):
        frames = order_frames(raw, cal, order)
        seed = stereo_point(frames, cal, PALETTE['orange'], z_min=0.75, z_max=0.855)
        if seed is None:
            continue
        try:
            base, score = rim(frames, cal, 'orange', seed['xyz'], [TABLE + HEIGHT['orange']], 0.028)
        except Stop:
            continue
        candidates.append((score - 5 * seed['stereo_gap_m'], order, base))
    if not candidates:
        raise Stop('shoulder order or outer cup unresolved')
    return max(candidates, key=lambda x: x[0])[1:]
LIP_Z = {'orange': 0.84, 'blue': 0.835, 'yellow': 0.819}

def plane_mask(mask, pose, fov, seed, z):
    """Intersect camera rays with z, rectifying to a 1 mm grid around seed."""
    h, w = mask.shape
    f = h / (2 * np.tan(np.deg2rad(fov) / 2))
    origin = pose[:3, 3]
    rays = pose[:3, :3] @ np.array([[1.0, 0.0, -(w - 1) / 2], [0.0, 1.0, -(h - 1) / 2], [0.0, 0.0, f]])
    if origin[2] <= z or (np.r_[seed[:2], z] - origin) @ pose[:3, 2] <= 0.08:
        raise Stop('invalid wrist viewpoint')
    xy = (z - origin[2]) * rays[:2] + np.outer(origin[:2] - seed[:2], rays[2])
    transform = np.vstack((1000 * xy + 80 * rays[2], rays[2]))
    return cv2.warpPerspective(mask.astype(np.float32), transform, (161, 161))

def fit_ring(mask, seed, color, span):
    """Score angular coverage and contrast outside each candidate circle."""
    offsets = np.arange(-span, span + 1)
    grid = np.stack(np.meshgrid(offsets, offsets), -1).reshape(-1, 2)
    grid = grid[np.linalg.norm(grid, axis=1) <= span]
    radius = round(1000 * RADIUS[color])

    def coverage(r):
        x, y = np.rint(80 + grid[:, None] + r * CIRCLE[:, :2]).astype(int).T
        return mask[y, x].mean(axis=0)
    edge = (coverage(radius - 1) + coverage(radius - 3)) / 2
    outside = coverage(radius + 5)
    score = edge - 0.65 * outside
    valid = (edge >= 0.4) & (score >= 0.23)
    inside = (coverage(7) + coverage(15)) / 2 if color == 'yellow' else None
    if inside is not None:
        valid |= (inside >= 0.65) & (outside < 0.2)
        score += 0.5 * inside
    if not valid.any():
        raise Stop(f'{color} wrist evidence unresolved')
    i = np.argmax(np.where(valid, score - 0.009 * np.linalg.norm(grid, axis=1), -np.inf))
    lip = np.r_[seed[:2] + grid[i] / 1000, LIP_Z[color]]
    evidence = dict(lip_m=lip.tolist(), edge=float(edge[i]), outside=float(outside[i]))
    if inside is not None:
        evidence['inside'] = float(inside[i])
    return (lip, evidence)

def wrist_stack(rgb, pose, fov, base, view):
    h, s, v = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
    masks = {'orange': (h >= 87) & (h <= 120) & (s >= 85) & (v >= 45), 'blue': (h >= 4) & (h < 25) & (s >= 95) & (v >= 65), 'yellow': (h >= 122) & (h <= 162) & (s >= 80) & (v >= 40)}
    lips = {}
    seed = base
    for color, span in (('orange', 16), ('blue', 10), ('yellow', 10)):
        mask = plane_mask(masks[color], pose, fov, seed, LIP_Z[color])
        lip, view[color] = fit_ring(mask, seed, color, span)
        if np.linalg.norm(lip[:2] - lips.get('orange', base)[:2]) > 0.013:
            raise Stop(f'{color} wrist alignment inconsistent')
        lips[color] = lip
        seed = lip
    return lips

def observe_stack(op, mount, base, rotation, move, log):
    views = log['wrist_views'] = []
    previous = None
    for offset in (None, 0.055, -0.055):
        if offset is not None:
            here = op.site()[:3, 3].copy()
            if here[2] < 1.16:
                yield from move(np.r_[here[:2], 1.2], 0.009)
            yield from move(np.r_[base[:2] + [0.0, offset], 1.2], 0.009)
            yield from op.wait(6, rotation)
            if op.done or op.site()[2, 3] < 1.17:
                raise Stop('high view unavailable')
        pose = op.site() @ mount[0]
        view = dict(camera_m=pose[:3, 3].tolist())
        views.append(view)
        try:
            lips = wrist_stack(op.last_obs['wrist_camera'], pose, mount[1], base, view)
        except Stop as exc:
            view['failure'] = str(exc)
            continue
        if previous is not None:
            if any((np.linalg.norm(lips[c] - previous[c]) > 0.008 for c in lips)):
                raise Stop('wrist views disagree')
            return {c: (lips[c] + previous[c]) / 2 for c in lips}
        if min((view[c]['edge'] for c in ('orange', 'blue'))) >= 0.55 and (view['yellow']['edge'] >= 0.55 or view['yellow']['inside'] >= 0.8):
            return lips
        previous = lips
    raise Stop('nested wrist geometry unconfirmed')

def check_support(frames, cal, supports):
    for color, initial in supports.items():
        current, _ = rim(frames, cal, color, initial, initial[2] + np.arange(-0.008, 0.025, 0.004))
        if np.linalg.norm(current - initial) > 0.013:
            raise Stop(f'{color} support shifted')

def unstack_motion(op, cal, rgb, log, mount):
    order, base = locate_stack(rgb(), cal)
    log.update(inferred_reversed=order != tuple(cal), pairs=[])
    frames = lambda: order_frames(rgb(), cal, order)
    rotation = op.down_rotation(np.array([0.0, 1.0, 0.0]))

    def move(goal, tol=0.005):
        if (yield from op.go(goal, rotation, tol=tol, limit=135)) > 2 * tol or op.done:
            raise Stop('motion obstructed or timed out')
    lips = (yield from observe_stack(op, mount, base, rotation, move, log))
    base = lips['orange']
    for top, side in (('yellow', -1), ('blue', 1)):
        supports = {'orange': base}
        if top == 'yellow':
            supports['blue'] = lips['blue']
            lip = lips[top]
            score = max((max(v[top]['edge'], v[top]['inside']) for v in log['wrist_views'] if 'failure' not in v))
        else:
            lip, score = rim(frames(), cal, top, lips[top], [LIP_Z[top]], 0.012)
            if np.linalg.norm(lip - lips[top]) > 0.012 or np.linalg.norm(lip - base) > 0.014:
                raise Stop('blue no longer aligned')
        check_support(frames(), cal, supports)
        pair = dict(top=top, support=next(reversed(supports)), relation='nested', rim_m=lip.tolist(), score=score, start=op.steps)
        log['pairs'].append(pair)
        yield from move(lip + 0.155 * UP, 0.009)
        op.grip = 1.0
        yield from op.wait(16, rotation)
        depth = op.site()[2, 3] - op.finger_bottom()
        pick = lip + (depth - 0.023) * UP
        yield from move(pick + 0.03 * UP)
        yield from move(pick, 0.003)
        command = 0.44 if top == 'yellow' else 0.25
        for grip in np.linspace(0.92, command, 12):
            op.grip = float(grip)
            yield from op.step(pick, rotation)
        yield from op.wait(10, rotation)
        measured = opening(op)
        aperture = pair['aperture'] = []
        limit = 0.28 if top == 'yellow' else 0.12
        for command in np.linspace(command, limit, 5):
            op.grip = float(command)
            yield from op.wait(8, rotation)
            delta = opening(op) - measured
            measured += delta
            demanded = 0.085 * (1 - command)
            aperture.append([float(command), float(measured), float(demanded - measured)])
            if demanded - measured >= 0.006 or op.done:
                break
        if op.done:
            raise Stop('inner expansion terminated')
        origin = op.site()[:3, 3].copy()
        pair['finger_bottom_m'] = float(op.finger_bottom())
        pair['tool_m'] = origin.tolist()
        try:
            yield from move(origin + 0.01 * UP, 0.0025)
            pair['probe_opening_m'] = opening(op)
            yield from move(origin + 0.024 * UP, 0.003)
            yield from move(origin + 0.041 * UP)
            check_support(frames(), cal, supports)
            yield from move(origin + 0.138 * UP)
            check_support(frames(), cal, supports)
            tool = op.site()[:3, 3].copy()
            expected = lip - 0.5 * HEIGHT[top] * UP + tool - origin
            held = held_center(frames(), cal, top, expected)
        except Stop:
            yield from op.go(origin, rotation, tol=0.004, limit=110)
            op.grip = 1.0
            yield from op.wait(14, rotation)
            yield from op.go(origin + 0.14 * UP, rotation, limit=110)
            raise
        pair['lift'] = op.steps
        target = base[:2] + [-0.065, 0.165 * side]
        carry = tool.copy()
        carry[:2] += target - held[:2]
        yield from move(carry, 0.008)
        carried = held_center(frames(), cal, top, np.r_[target, held[2]])
        correction = np.clip(target - carried[:2], -0.016, 0.016)
        release = op.site()[:3, 3].copy()
        release[:2] += correction
        release[2] = origin[2] - (lip[2] - HEIGHT[top] - TABLE) + 0.004
        yield from move(release, 0.004)
        op.grip = 1.0
        yield from op.wait(16, rotation)
        yield from move(release + 0.125 * UP, 0.009)
        yield from op.wait(22)
        placed, _ = rim(frames(), cal, top, target, [TABLE + HEIGHT[top]], 0.024)
        if np.linalg.norm(placed[:2] - target) > 0.026:
            raise Stop(f'{top} placement unresolved')
        pair['placed'] = op.steps
    return 'released'

def held_center(frames, cal, color, expected):
    point = stereo_point(frames, cal, PALETTE[color], z_min=expected[2] - 0.04, z_max=expected[2] + 0.04, near=expected)
    if point is not None and np.linalg.norm(point['xyz'] - expected) <= 0.042:
        return point['xyz']
    half = 0.5 * HEIGHT[color]
    lip, _ = rim(frames, cal, color, expected, expected[2] + half + np.arange(-0.024, 0.025, 0.006), 0.02)
    return lip - half * UP

def opening(op):
    return .085 * (1 - op.measured_grip)


def unstack_cups(op, calibration, mount):
    log = {}
    try:
        log["phase"] = yield from unstack_motion(op, calibration, lambda: op.last_obs, log, mount)
    except Stop as stop:
        log["phase"] = str(stop)
    return log
