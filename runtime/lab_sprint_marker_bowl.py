import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from lab_camera_policy import COLOR_RANGES, observed_near_tool, order_frames, rays, shoulder_order, stereo_point
from lab_skills import project
from lab_skills_extra import HALF, RIM_Z as BASKET_RIM_Z, locate, projected_rims
from types import SimpleNamespace
from lab_skills_extra import distance_map
RADIUS = 0.105
LID_TOP = 0.802

def pixels(values, image, model):
    xy = np.rint(project(values.reshape(-1, 3), image, model)).astype(int)
    height, width = image.shape[:2]
    xy[:, 0] = np.clip(xy[:, 0], 0, width - 1)
    xy[:, 1] = np.clip(xy[:, 1], 0, height - 1)
    return (xy[:, 1], xy[:, 0])

def fit(op, cal, swapped, height=LID_TOP, near=None, radius=RADIUS):
    if near is None:
        x = np.arange(0.435, 0.57, 0.004)
        y = np.arange(-0.178, -0.055, 0.004)
    else:
        x = near[0] + np.arange(-0.035, 0.036, 0.005)
        y = near[1] + np.arange(-0.035, 0.036, 0.005)
    xy = np.stack(np.meshgrid(x, y, indexing='ij'), -1).reshape(-1, 2)
    angles = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    circle = np.c_[np.cos(angles), np.sin(angles)]
    rim_xy = xy[:, None, :] + circle[None, :, :] * radius
    rim = np.concatenate((rim_xy, np.full((*rim_xy.shape[:2], 1), height)), axis=-1)
    inner_xy = xy[:, None, :] + circle[::4][None, :, :] * 0.07
    inner = np.concatenate((inner_xy, np.full((*inner_xy.shape[:2], 1), height)), axis=-1)
    images = [op.last_obs[name] for name in cal]
    if swapped:
        images.reverse()
    observations = [(view, distance_map(view), cv2.cvtColor(view, cv2.COLOR_RGB2GRAY)) for view in images]
    candidates = []
    for views in (observations, observations[::-1]):
        costs = []
        for (image, distance, gray), model in zip(views, cal.values()):
            edge = distance[pixels(rim, image, model)].reshape(len(xy), -1)
            surface = gray[pixels(inner, image, model)].reshape(len(xy), -1)
            costs.append(np.minimum(edge, 9.0).mean(axis=1) + 0.03 * np.maximum(surface.mean(axis=1) - 125.0, 0.0))
        joint = np.mean(costs, axis=0)
        index = np.argmin(joint)
        candidates.append((float(joint[index]), xy[index]))
    loss, center = min(candidates, key=lambda match: match[0])
    return center if loss < 5.2 else None
X0, Y0, Z = (0.28, -0.38, 0.752)
S = 0.001
W, H = (485, 410)

def segment(rgb, cal, height=Z, bounds=((0.3, 0.67), (-0.35, -0.115)), min_length=0.07):
    panel_height = max(H, int(np.ceil((bounds[1][1] - Y0) / S)) + 8)
    corners = np.array([[X0, Y0, height], [X0 + W * S, Y0, height], [X0, Y0 + panel_height * S, height], [X0 + W * S, Y0 + panel_height * S, height]])
    uv = project(corners, rgb, cal).astype('float32')
    h = cv2.getPerspectiveTransform(uv, np.float32([[0, 0], [W, 0], [0, panel_height], [W, panel_height]]))
    panel = cv2.warpPerspective(rgb, h, (W, panel_height))
    gray = cv2.cvtColor(panel, cv2.COLOR_RGB2GRAY)
    candidates = []
    for threshold in (48, 65, 83, 102):
        mask = ((gray > 3) & (gray < threshold)).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        _, labels, stats, centres = cv2.connectedComponentsWithStats(mask)
        for label, centre in enumerate(centres[1:], 1):
            area = stats[label, cv2.CC_STAT_AREA]
            if not 120 < area < 2800:
                continue
            rows, columns = np.where(labels == label)
            xy = np.column_stack((columns, rows))
            _, _, axes = np.linalg.svd(xy - centre, full_matrices=False)
            along, across = ((xy - centre) @ axes.T * S).T
            length, width = (np.ptp(along), np.ptp(across))
            point = np.array([X0, Y0]) + centre * S
            if not (min_length < length < 0.19 and 0.002 < width < 0.034 and all((lo < v < hi for v, (lo, hi) in zip(point, bounds)))):
                continue
            axis = axes[0] if axes[0, 0] > 0 else -axes[0]
            rear = point - axis * 0.5 * length
            quality = abs(length - 0.14) + 1.4 * max(0, width - 0.012)
            candidates.append((quality, point, rear))
    return sorted(candidates, key=lambda match: match[0])[:12]
TABLE = 0.75
SHAFT = TABLE + 0.004
BOUNDS = ((0.32, 0.56), (-0.32, -0.12))

def locate(frames, cal, orders, expected=None):
    """Require matching long silhouettes in both table-plane rectifications."""
    choices = []
    for reverse in orders:
        images = list(frames.values())[::-1 if reverse else 1]
        left, right = [segment(rgb, cfg, SHAFT, BOUNDS, min_length=0.105) for rgb, cfg in zip(images, cal.values())]
        for q, a, rear_a in left:
            for r, b, rear_b in right:
                u, v = (a - rear_a, b - rear_b)
                lengths = np.linalg.norm([u, v], axis=1)
                gap = np.linalg.norm(a - b)
                if gap > 0.014 or abs(lengths[0] - lengths[1]) > 0.014:
                    continue
                if u @ v < 0.98 * lengths.prod():
                    continue
                center = (a + b) / 2
                prior = 0.0 if expected is None else np.linalg.norm(center - expected)
                if prior > 0.045:
                    continue
                axis = (u + v) / np.linalg.norm(u + v)
                choices.append((q + r + gap + prior, center, axis, lengths.mean(), reverse, gap))
    return min(choices, key=lambda x: x[0], default=None)

def wing_scores(gray, cfg, center, axis, half):
    """Measure narrow dark lines on both sides of the occluded pinch point."""
    along = np.linspace(0.024, min(0.064, half - 0.005), 18)
    normal = np.array([-axis[1], axis[0], 0.0])
    strips = center + np.r_[-along, along][:, None, None] * np.r_[axis, 0.0] + np.array([-0.014, -0.002, 0.0, 0.002, 0.014])[:, None] * normal
    uv = project(strips.reshape(-1, 3), gray, cfg).reshape(-1, 5, 2).astype(np.float32)
    values = cv2.remap(gray, uv, None, cv2.INTER_LINEAR, borderValue=255).astype(float)
    core = values[:, 1:4].mean(axis=1)
    contrast = values[:, [0, 4]].mean(axis=1) - core
    return ((core < 108) & (contrast > 20)).reshape(2, -1).mean(axis=1)

def verify(frames, cal, reverse, predicted, axis, half, lifted, log):
    """Compare the same RGB against tool-following and stationary hypotheses."""
    views = list(frames.values())
    if reverse:
        views.reverse()
    scores = []
    for rgb, cfg in zip(views, cal.values()):
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        scores.append([wing_scores(gray, cfg, predicted + [0.0, 0.0, dz], axis, half) for dz in ((-0.005, 0.0, 0.005) if lifted else (0.0,))])
    scores = np.asarray(scores)
    best = int(scores.mean(axis=(0, 2)).argmax())
    wings = scores[:, best]
    log.update(predicted_m=predicted.tolist(), wing_support=wings.tolist(), height_adjustment_m=(best - 1) * 0.005 if lifted else 0.0)
    visible = wings.max(axis=0).min() >= 0.5 and wings.max(axis=1).min() >= 0.4
    if not lifted:
        return visible
    floor = np.array([wing_scores(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), cfg, np.r_[log['source_xy_m'], SHAFT], axis, half) for rgb, cfg in zip(views, cal.values())])
    log['table_support'] = floor.tolist()
    return visible and wings.mean() > floor.mean() + 0.15

def approach(op, xy, rotation, clearance, report):
    """Use measured fingertip height, including the final servo settling error."""
    depth = op.site()[2, 3] - op.finger_bottom()
    if (yield from op.go(np.r_[xy, TABLE + depth + 0.02], rotation, tol=0.003, limit=100)) > 0.006:
        return False
    stable = 0
    for _ in range(45):
        site = op.site()[:3, 3]
        gap = op.finger_bottom() - TABLE
        error = np.linalg.norm(site[:2] - xy)
        report.update(tip_gap_m=float(gap), xy_error_m=float(error))
        if op.done or op.ik_fail_run >= 8 or gap < 0 or (error > 0.007):
            return False
        stable = stable + 1 if error < 0.002 and 0.0001 <= gap <= clearance + 0.0007 else 0
        if stable >= 3:
            return True
        dz = np.clip(clearance - gap, -0.0015, 0.0015)
        yield from op.step(np.r_[xy, site[2] + dz], rotation)
    return False

def marker_in_bowl(op, cal, frames):
    report = {'attempts': []}
    yield from op.wait(12)
    rest = op.site().copy()
    first = frames()
    goal = fit(SimpleNamespace(last_obs=first), cal, False, height=0.791, near=np.array([0.61, 0.1]), radius=0.101)
    if goal is None:
        return dict(report, phase='receiver not localized')
    report['goal'] = goal.tolist()
    expected = None
    for attempt, clearance in enumerate((0.0012, 0.0005)):
        row = {'target_gap_m': clearance}
        report['attempts'].append(row)
        seed = locate(first, cal, (False, True), expected)
        if seed is None:
            return dict(report, phase='marker stereo pose unavailable')
        yield from op.wait(4)
        fresh = locate(frames(), cal, (seed[4],), seed[1])
        if fresh is None or np.linalg.norm(fresh[1] - seed[1]) > 0.005 or fresh[2] @ seed[2] < 0.99:
            return dict(report, phase='marker pose unstable')
        _, center, axis, half, reverse, gap = fresh
        row.update(center_m=center.tolist(), axis=axis.tolist(), length_m=float(2 * half), stereo_gap_m=float(gap), reversed_match=reverse)
        rotation = op.down_rotation(np.r_[-axis[1], axis[0], 0.0])
        hover = np.r_[center, SHAFT + 0.15]
        if (yield from op.go(hover, rotation, tol=0.006, limit=120)) > 0.01:
            return dict(report, phase='hover unreachable')
        yield from op.wait(4, rotation)
        row['pregrasp'] = {}
        if not verify(frames(), cal, reverse, np.r_[center, SHAFT], axis, half, False, row['pregrasp']):
            return dict(report, phase='marker lost at hover')
        if not (yield from approach(op, center, rotation, clearance, row)):
            return dict(report, phase='outside grasp envelope')
        measured_gaps = []
        for step in range(32):
            site = op.site()[:3, 3].copy()
            gap = op.finger_bottom() - TABLE
            measured_gaps.append(float(gap))
            dz = np.clip(clearance - gap, -0.0023, 0.0023)
            op.grip = min(1.0, (step + 1) / 12)
            yield from op.step(np.r_[center, site[2] + dz], rotation)
            if op.done or gap < -0.0018 or gap > 0.016 or (np.linalg.norm(op.site()[:2, 3] - center) > 0.005):
                row['pinch_tip_gaps_m'] = measured_gaps
                return dict(report, phase='pinch outside envelope')
        row['pinch_tip_gaps_m'] = measured_gaps
        if not -0.001 <= op.finger_bottom() - TABLE <= 0.005:
            return dict(report, phase='pinch height not stable')
        origin = op.site()[:3, 3].copy()
        row['lifts'] = []
        for rise in (0.032, 0.132):
            error = (yield from op.go(origin + [0.0, 0.0, rise], rotation, tol=0.003, limit=130))
            yield from op.wait(5, rotation)
            tool = op.site()[:3, 3].copy()
            delta = tool - origin
            check = {'source_xy_m': center.tolist(), 'tool_delta_m': delta.tolist()}
            row['lifts'].append(check)
            if op.done or error > 0.006 or abs(delta[2] - rise) > 0.006 or (np.linalg.norm(delta[:2]) > 0.006):
                return dict(report, phase='vertical lift unreachable')
            prediction = np.r_[center, SHAFT] + delta
            if not verify(frames(), cal, reverse, prediction, axis, half, True, check):
                row['failed_lift_m'] = rise
                break
        else:
            place = np.r_[goal + tool[:2] - prediction[:2], tool[2]]
            if (yield from op.go(place, rotation, tol=0.007, limit=130)) > 0.012 or op.done:
                return dict(report, phase='bowl unreachable')
            depth = op.site()[2, 3] - op.finger_bottom() - 0.0015
            if (yield from op.go(np.r_[place[:2], 0.764 + depth], rotation, tol=0.006, limit=115)) > 0.01 or op.done:
                return dict(report, phase='release unreachable')
            op.grip = 0.0
            yield from op.wait(17, rotation)
            yield from op.go(op.site()[:3, 3] + [0.0, 0.0, 0.12], rotation, tol=0.01, limit=100)
            return dict(report, phase='released')
        if (yield from op.go(origin + [0.0, 0.0, 0.009], rotation, tol=0.003, limit=110)) > 0.006:
            return dict(report, phase='recovery descent failed')
        op.grip = 0.0
        yield from op.wait(15, rotation)
        if (yield from op.go(hover, rotation, tol=0.008, limit=110)) > 0.014 or op.done:
            return dict(report, phase='recovery retreat failed')
        if not attempt:
            if (yield from op.go(rest[:3, 3], rest[:3, :3], tol=0.01, limit=120)) > 0.018:
                return dict(report, phase='recovery view unreachable')
            yield from op.wait(10)
            expected, first = (center, frames())
    return dict(report, phase='marker lift not verified')
