import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from lab_camera_policy import COLOR_RANGES, observed_near_tool, order_frames, rays, shoulder_order, stereo_point
from lab_skills import project
from lab_skills_extra import HALF, RIM_Z as BASKET_RIM_Z, locate, projected_rims
from scipy import ndimage
from lab_sprint_marker_bowl import approach, verify, segment
TABLE = 0.75
SHAFT = TABLE + 0.004
BOUNDS = ((0.32, 0.56), (0.065, 0.24))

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

def footprint(frames, cal, reverse):
    """Intersect both silhouettes through the body and handle height."""
    views = list(frames.values())
    if reverse:
        views.reverse()
    for color in ('red', 'blue'):
        result = silhouette_footprint(views, cal, color)
        if result is not None:
            return result
    return None

def silhouette_footprint(views, cal, color):
    seed = stereo_point(dict(zip(cal, views)), cal, color, z_min=0.753, z_max=0.85)
    if seed is None or seed['stereo_gap_m'] > 0.025:
        return None
    offsets = np.arange(-0.104, 0.105, 0.002)
    xy = seed['xyz'][:2] + np.stack(np.meshgrid(offsets, offsets), -1)
    masks = []
    for rgb in views:
        r, g, b = np.moveaxis(rgb.astype(np.int16), -1, 0)
        if color == 'red':
            selected = (r > 37) & (r - g > 20) & (r - b > 13)
        else:
            selected = (b > 40) & (b - np.maximum(r, g) > 16)
        masks.append(ndimage.binary_fill_holes(ndimage.binary_closing(selected, iterations=2)))
    slices = []
    for dz in (0.004, 0.01, 0.025, 0.042, 0.06, 0.078):
        world = np.c_[xy.reshape(-1, 2), np.full(xy.size // 2, TABLE + dz)]
        both = np.ones(len(world), dtype=bool)
        for mask, cfg in zip(masks, cal.values()):
            u, v = project(world, mask, cfg).T
            both &= ndimage.map_coordinates(mask, [v, u], order=0, mode='constant')
        labels, count = ndimage.label(both.reshape(xy.shape[:2]))
        if not count:
            return None
        region = labels == 1 + np.argmax(np.bincount(labels.ravel())[1:])
        if region.sum() < 280 or region[[0, -1]].any() or region[:, [0, -1]].any():
            return None
        slices.append(region)
    base = xy[slices[0] | slices[1]]
    lip = xy[slices[-1]]
    center = (base.mean(0) + lip.mean(0)) / 2
    occupied = np.logical_or.reduce(slices)
    outline = xy[occupied & ~ndimage.binary_erosion(occupied)]
    if np.linalg.norm(center - seed['xyz'][:2]) > 0.026 or np.ptp(base, axis=0).min() < 0.045 or np.ptp(outline, axis=0).max() > 0.154:
        return None
    return (center, outline)

def choose_place(source, axis, half, mug, outline, log):
    """Keep the entire straight carry and opening hand on one side of the mug."""
    normal = np.array([-axis[1], axis[0]])
    span = max(0.074, half + 0.005)
    best = None
    for angle in np.linspace(0, 2 * np.pi, 72, endpoint=False):
        direction = np.array([np.cos(angle), np.sin(angle)])
        edge = ((outline - mug) @ direction).max()
        along, across = (abs(axis @ direction), abs(normal @ direction))
        pen = span * along + 0.006
        hand = 0.032 * along + 0.064 * across
        for distance in (0.145, 0.153, 0.16, 0.165):
            goal = mug + distance * direction
            margin = min(distance, (source - mug) @ direction) - edge
            if margin - pen < 0.02 or margin - hand < 0.027:
                continue
            extent = np.maximum(span * abs(axis) + 0.006, 0.032 * abs(axis) + 0.064 * abs(normal))
            if np.any(goal - extent < [0.3, -0.31]) or np.any(goal + extent > [0.7, 0.29]) or np.linalg.norm(goal) > 0.62:
                continue
            score = np.linalg.norm(goal - source) + 0.12 * along + 2 * abs(distance - 0.15)
            if best is None or score < best[0]:
                best = (score, goal)
                log.update(planned_span_m=float(2 * span), planned_distance_m=distance, shaft_clearance_m=float(margin - pen), hand_clearance_m=float(margin - hand))
    return None if best is None else best[1]

def marker_beside_mug(op, cal, frames):
    report = {'attempts': []}
    rest = op.site().copy()
    first = frames()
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
        mug = footprint(first, cal, reverse)
        if mug is None:
            return dict(report, phase='mug footprint unavailable')
        receiver, outline = mug
        row.update(mug_xy_m=receiver.tolist(), mug_extent_m=np.ptp(outline, axis=0).tolist())
        goal = choose_place(center, axis, half, receiver, outline, row)
        if goal is None:
            return dict(report, phase='no clear placement')
        report['goal'] = goal.tolist()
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
            if (yield from op.go(place, rotation, tol=0.004, limit=130)) > 0.007 or op.done:
                return dict(report, phase='placement unreachable')
            release = np.r_[place[:2], origin[2] + 0.004]
            if (yield from op.go(release, rotation, tol=0.002, limit=115)) > 0.004 or op.done:
                return dict(report, phase='release unreachable')
            row['release_gap_m'] = float(op.finger_bottom() - TABLE)
            if not 0.001 <= row['release_gap_m'] <= 0.012:
                return dict(report, phase='unsafe release height')
            op.grip = 0.0
            yield from op.wait(17, rotation)
            if (yield from op.go(op.site()[:3, 3] + [0.0, 0.0, 0.12], rotation, tol=0.01, limit=100)) > 0.016:
                return dict(report, phase='retreat failed')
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
