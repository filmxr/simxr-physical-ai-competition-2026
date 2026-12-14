import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from lab_camera_policy import COLOR_RANGES, observed_near_tool, order_frames, rays, shoulder_order, stereo_point
from lab_skills import project
from lab_skills_extra import HALF, RIM_Z as BASKET_RIM_Z, locate, projected_rims
HANDLE_Z = 1.0764
X0, Y0 = (0.255, -0.175)
SCALE = 0.001
WIDTH, HEIGHT = (350, 220)

def handle_detections(rgb, cal, handle_height=HANDLE_Z):
    corners = np.array([[X0, Y0, handle_height], [X0 + WIDTH * SCALE, Y0, handle_height], [X0, Y0 + HEIGHT * SCALE, handle_height], [X0 + WIDTH * SCALE, Y0 + HEIGHT * SCALE, handle_height]])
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
        proposals.append((score, np.array([x, y, handle_height]), axis))
    return (sorted(proposals, key=lambda x: x[0]), image)
FLOOR, RIM, HANDLE_HEIGHT = (0.9026, 1.0046, 0.951)
TABLE = 0.75
HALF = np.array([0.043, 0.029, 0.013])
CENTER_Z = FLOOR + HALF[2]
TOP_Z = CENTER_Z + HALF[2]

def sponge_mask(rgb):
    return cv2.inRange(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV), (16, 49, 36), (59, 255, 255))

def drawer_candidates(raw, cal):
    options = []
    for reverse in (False, True):
        views = []
        for image, cfg in zip(raw[::-1] if reverse else raw, cal.values()):
            proposals, _ = handle_detections(image, cfg, handle_height=HANDLE_HEIGHT)
            views.append([(cost, p, a) for cost, p, a in proposals[:5] if 0.35 < p[0] < 0.47 and -0.095 < p[1] < 0.019 and (abs(a[1]) < 0.16)])
        for i, proposals in enumerate(views):
            for cost, centre, axis in proposals:
                gap = min((np.linalg.norm(centre - p) for _, p, a in views[1 - i] if a @ axis > 0.98), default=1.0)
                outward = np.r_[-axis[1], axis[0], 0.0]
                options.append((cost + min(gap * 150, 4.0), reverse, centre, outward))
    return sorted(options, key=lambda row: row[0])

def fit_patch(contour, pose, focal, principal):
    """Intersect the RGB centroid ray with the top, then account for visible sides."""
    moments = cv2.moments(contour)
    area = moments['m00']
    if area < 120:
        return None
    uv = np.array([moments['m10'], moments['m01']]) / area
    origin, basis = (pose[:3, 3], pose[:3, :3])
    ray = basis @ np.r_[(uv - principal) / focal, 1.0]
    if ray[2] >= -0.12 or origin[2] <= TOP_Z:
        return None
    top = origin + ray * ((TOP_Z - origin[2]) / ray[2])
    if np.linalg.norm(top - origin) > 1.1:
        return None
    hull = cv2.convexHull(contour.astype(np.float32))
    hull_area = cv2.contourArea(hull)
    if area < 0.76 * hull_area:
        return None
    corners = np.array(list(np.ndindex(2, 2, 2))) * 2 - 1
    angles = np.deg2rad(np.arange(-90, 90, 3))
    rotations = Rotation.from_euler('z', angles[:, None]).as_matrix()
    boxes = corners * HALF @ rotations.transpose(0, 2, 1)
    extent = np.ptp(hull[:, 0], axis=0)
    best = None
    for height in np.linspace(TOP_Z, CENTER_Z, 4):
        source = top + ray * ((height - TOP_Z) / ray[2])
        source[2] = CENTER_Z
        local = (boxes + source - origin) @ basis
        if local[..., 2].min() <= 0:
            continue
        pixels = (principal + focal * local[..., :2] / local[..., 2:]).astype(np.float32)
        for angle, points in zip(angles, pixels):
            ratios = extent / np.maximum(np.ptp(points, axis=0), 1.0)
            if np.any(np.abs(ratios - 1.0) > 0.18):
                continue
            shape = cv2.convexHull(points)
            overlap, _ = cv2.intersectConvexConvex(hull, shape)
            iou = overlap / (hull_area + cv2.contourArea(shape) - overlap)
            if iou >= 0.76 and (best is None or iou > best[0]):
                best = (iou, source, angle)
    return best

def locate(op, mount, drawers):
    rgb = op.last_obs['wrist_camera']
    h, w = rgb.shape[:2]
    pose = op.site() @ mount[0]
    focal = h / (2 * np.tan(np.deg2rad(mount[1]) / 2))
    mask = sponge_mask(rgb)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    choices = []
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:8]:
        x, y, width, height = cv2.boundingRect(contour)
        if min(x, y, w - x - width, h - y - height) < 2:
            continue
        fit = fit_patch(contour, pose, focal, (np.array([w, h]) - 1) / 2)
        if fit is None:
            continue
        iou, source, yaw = fit
        jaw = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
        for score, reverse, centre, outward in drawers:
            side = np.array([outward[1], -outward[0], 0.0])
            delta = source - centre
            depth = -delta @ outward
            long_axis = np.array([np.cos(yaw), np.sin(yaw), 0.0])
            if abs(delta @ side) > 0.06 or not 0.084 < depth < 0.124:
                continue
            span = max(HALF[0] * abs(long_axis @ outward) + HALF[1] * abs(jaw @ outward), 0.055 * abs(jaw @ outward) + 0.012 * abs(long_axis @ outward))
            if depth - span < 0.042 or depth + span > 0.167:
                continue
            closing = jaw if jaw @ outward >= 0 else -jaw
            choices.append((score + 12 * (1 - iou), reverse, centre, outward, source, closing, iou))
    return min(choices, key=lambda item: item[0], default=None)

def survey(op, mount, drawers):
    _, _, centre, outward = drawers[0]
    side = np.r_[outward[1], -outward[0], 0.0]
    rotation = op.down_rotation(side)
    for view, across in enumerate((None, 0.0, 0.045, -0.045)):
        if op.done:
            break
        if across is not None:
            peek = centre - 0.085 * outward + across * side
            peek[2] = 1.245
            if (yield from op.go(peek, rotation, tol=0.009, limit=120)) > 0.023:
                continue
            yield from op.wait(7, rotation)
        match = locate(op, mount, drawers)
        if match is None:
            continue
        yield from op.wait(3, rotation if view else None)
        check = locate(op, mount, drawers)
        if check is not None and check[1] == match[1] and (np.linalg.norm(check[2] - match[2]) < 0.012) and (np.linalg.norm(check[4] - match[4]) < 0.008) and (abs(check[5] @ match[5]) > 0.97):
            return (view, check)
    return None

def visible_at(frames, cal, point):
    """Check for a colored component near the predicted carried sponge."""
    for rgb, cfg in zip(frames, cal.values()):
        projections = project(np.vstack((point, point + 0.045 * np.eye(3))), rgb, cfg)
        uv = projections[0]
        radius = max(6.0, np.linalg.norm(projections[1:] - uv, axis=1).max())
        _, _, stats, centres = cv2.connectedComponentsWithStats(sponge_mask(rgb))
        for stat, centre in zip(stats[1:], centres[1:]):
            if stat[cv2.CC_STAT_AREA] >= 12 and np.linalg.norm(centre - uv) < radius:
                return True
    return False

def sponge_out_of_drawer(op, cal, mount, shoulders, *, drawers=None):
    yield from op.wait(12)
    if drawers is None: drawers = drawer_candidates(shoulders(), cal)
    if not drawers:
        return {'phase': 'middle handle unresolved'}
    found = (yield from survey(op, mount, drawers))
    if found is None:
        return {'phase': 'no verified exposed sponge'}
    view, (_, reverse, centre, outward, source, jaw, iou) = found
    report = dict(handle_m=centre.tolist(), source_m=source.tolist(), jaw=jaw.tolist(), wrist_view=view, silhouette_iou=float(iou), inferred_reversed=reverse)
    rotation = op.down_rotation(jaw)

    def move(point, tol=0.006):
        error = (yield from op.go(point, rotation, tol=tol, limit=155))
        return not op.done and error < tol + 0.005
    hover = source + [0.0, 0.0, 0.23]
    if not (yield from move(hover)):
        return dict(report, phase='hover blocked')
    yield from op.wait(7, rotation)
    drop = op.site()[2, 3] - op.finger_bottom()
    pick = np.r_[source[:2], FLOOR + 0.005 + drop]
    if not (yield from move(pick + [0.0, 0.0, 0.034])) or not (yield from move(pick, 0.003)):
        return dict(report, phase='descent blocked')
    if not FLOOR + 0.001 <= op.finger_bottom() <= TOP_Z - 0.009:
        return dict(report, phase='finger depth uncertain')
    for grip in (0.16, 0.32, 0.55, 0.8, 1.0):
        op.grip = grip
        yield from op.wait(4, rotation)
    yield from op.wait(8, rotation)
    start = op.site()[:3, 3].copy()
    lift = start + [0.0, 0.0, 0.16]
    if not (yield from move(lift)) or op.finger_bottom() < RIM + 0.025:
        return dict(report, phase='lift blocked')

    def carried():
        raw = shoulders()
        return visible_at(raw[::-1] if reverse else raw, cal, source + op.site()[:3, 3] - start)
    if not carried():
        return dict(report, phase='lift unconfirmed')
    goal = np.r_[centre[:2] + 0.218 * outward[:2], TABLE + HALF[2] + 0.008]
    place = goal + start - source
    if not (yield from move(np.r_[place[:2], lift[2]])):
        return dict(report, phase='transfer blocked')
    if not carried():
        return dict(report, phase='carry unconfirmed')
    if not (yield from move(place + [0.0, 0.0, 0.035])) or not (yield from move(place, 0.004)):
        return dict(report, phase='placement blocked')
    op.grip = 0.0
    yield from op.wait(18, rotation)
    clear = (yield from move(place + [0.0, 0.0, 0.125]))
    return dict(report, phase='released' if clear else 'retreat blocked', goal_m=goal.tolist())
