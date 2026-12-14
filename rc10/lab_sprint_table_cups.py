"""Inside grasps for nesting, using the ordered live RGB and measured arm only."""
import cv2
import numpy as np
from lab_camera_policy import COLOR_RANGES
from lab_skills import project
from lab_camera_policy import observed_near_tool, order_frames, shoulder_order, stereo_point
from lab_carry import trajectory, travel
from lab_cup_rim import locate_rim


HEIGHT = {'orange': 0.09, 'blue': 0.08, 'yellow': 0.06}


def _lower_axis(views, cameras, color, base):
    """Intersect columns through the lower walls, away from the pads and lip."""
    rows = []
    rhs = []
    (lo, hi), sat, value = COLOR_RANGES[color]
    # The band is below the grip and above the curved bottom silhouette.
    radius = {'orange': .042, 'blue': .033, 'yellow': .023}[color]
    for name, camera in cameras.items():
        rgb = views[name]
        h, w = rgb.shape[:2]
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        mask = cv2.inRange(hsv, (lo, sat, value), (hi, 255, 255))
        pose = np.asarray(camera['camera_to_world'])
        f = h / (2*np.tan(np.deg2rad(camera['vertical_fov_deg'])/2))
        points = np.tile(base, (2, 1))
        points[:, 2] += HEIGHT[color]*np.array([.22, .43])
        (x, y1), (_, y2) = project(points, rgb, camera)
        z = points[:, 2].mean()
        depth = (points.mean(0) - pose[:3, 3]) @ pose[:3, 2]
        if depth <= .1:
            return None
        width = 2*radius*f/depth
        centers = []
        for y in range(max(0, round(y2)), min(h, round(y1)+1)):
            cols = np.flatnonzero(mask[y])
            cols = cols[abs(cols-x) < .88*width]
            if len(cols) < .58*width:
                continue
            if .67*width < cols[-1]-cols[0]+1 < 1.33*width:
                centers.append((cols[0]+cols[-1])*.5)
        if len(centers) < 2 or np.std(centers) > 1.6:
            return None
        u = (np.mean(centers)-(w-1)/2)/f
        normal = pose[:3, 0] - u*pose[:3, 2]
        rows.append(normal[:2])
        rhs.append(normal @ pose[:3, 3] - normal[2]*z)
    if len(rows) != 2 or abs(np.linalg.det(rows)) < .4:
        return None
    xy = np.linalg.solve(rows, rhs)
    if np.linalg.norm(xy - base[:2]) < .017:
        return xy
    return None


def _inside_grasp(op, pick, rotation, color):
    """Expand from inside the lip as in the camera-only unstack controller."""
    start, limit = (.25, .12) if color == 'blue' else (.44, .28)
    # Expand symmetrically at a fixed measured wrist pose. Repeated IK at
    # a moving stop can walk the pads up the wall before lift.
    opening = np.repeat(op.hold(), 13, axis=0)
    opening[:, 7] = np.interp(np.arange(13), [0, 9], [1., start])
    op.grip = start
    yield opening
    for command in np.linspace(start, limit, 4):
        op.grip = float(command)
        yield np.repeat(op.hold(), 4, axis=0)
        # Require a measured obstruction to opening, not a fully open hand.
        if (op.measured_grip - command) * .085 >= .006:
            print("Cup inside", color, round(op.measured_grip, 4), flush=True)
            return op.measured_grip < .88
    return False


def _stroke(op, goal, rotation, count, tol=.005):
    """Stop for measured position and camera feedback at each stroke end."""
    start = op.site()[:3, 3]
    path = [(start + t*(goal-start), rotation) for t in travel(count)]
    batch = trajectory(op, path + [path[-1]]*2)
    if batch is None:
        return False
    yield batch
    if op.ik_fail_run or np.linalg.norm(goal - op.site()[:3, 3]) > .024:
        return False
    return (yield from op.go(goal, rotation, tol=tol, limit=6)) < tol + .004


def _engaged(op):
    # During slip the fingers drift out to the free opening target.
    return op.grip+.045 < op.measured_grip < .88 and not op.ik_fail_run


def _blue_depth(views, cameras, tool, xy):
    """Measure tool to cup bottom from the lower silhouette, above the receiver."""
    heights = []
    (lo, hi), sat, value = COLOR_RANGES['blue']
    for name, camera in cameras.items():
        rgb = views[name]
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        mask = cv2.inRange(hsv, (lo, sat, value), (hi, 255, 255))
        h, w = mask.shape
        pose = np.asarray(camera['camera_to_world'])
        f = h / (2*np.tan(np.deg2rad(camera['vertical_fov_deg'])/2))
        # Find a single substantial blue wall near the carried axis.
        center = np.r_[xy, tool[2]-.033]
        distance = (center - pose[:3, 3]) @ pose[:3, 2]
        if distance <= .1:
            return None
        width = .070*f/distance
        u, v = project(center[None, :], rgb, camera)[0]
        _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        candidates = [i for i, (x, y, dx, dy, area) in enumerate(stats) if i
                      and abs(x + dx/2 - u) < .45*width and abs(y + dy/2 - v) < .65*width
                      and .68*width < dx < 1.45*width and area > .36*width**2]
        if len(candidates) != 1:
            return None
        counts = np.count_nonzero(labels == candidates[0], axis=1)
        rows = np.flatnonzero(counts > .22*width)
        if len(rows) < .5*width:
            return None
        # Plane through the bottom image row, tangent to the circular foot.
        slope = (rows[-1]+.5 - (h-1)/2)/f
        normal = pose[:3, 1] - slope*pose[:3, 2]
        if normal[2] > -.5:
            return None
        z = (normal @ pose[:3, 3] - normal[:2] @ xy - .033*np.linalg.norm(normal[:2]))/normal[2]
        heights.append(z)
    if len(heights) != 2 or np.ptp(heights) > .014:
        return None
    depth = tool[2] - np.mean(heights)
    return float(depth) if .042 < depth < .096 else None


def _align_blue(op, frames, cal, rotation, destination, place, nominal):
    """Finish lateral travel above the rim. Recheck the cup before entering."""
    if not (yield from _stroke(op, place, rotation, 10)) or not _engaged(op):
        return None
    tool = op.site()[:3, 3]
    views = frames()
    axis = _lower_axis(views, cal, 'blue', tool - [0., 0., nominal])
    if axis is None:
        return None
    depth = _blue_depth(views, cal, tool, axis)
    if depth is None:
        return None
    # A cup can slide down the pads during transit. A small discrepancy
    # is consistent with silhouette quantization at the far shoulder.
    offset = depth if depth > nominal + .010 else nominal
    axis = _lower_axis(views, cal, 'blue', tool - [0., 0., offset])
    if axis is None or np.linalg.norm(axis - destination) > .014:
        return None
    correction = np.clip(destination - axis, -.006, .006)
    place[:2] = tool[:2] + correction
    print("Cup blue alignment", round(depth, 5), round(offset, 5),
          correction.round(5), round(op.measured_grip, 4), flush=True)
    return offset


def stack_table_cups(op, cal, index):
    swap = index == 2
    feed = list(cal)
    if swap:
        feed.reverse()
    raw = lambda: order_frames(op.last_obs, cal, feed)
    order = shoulder_order(raw(), cal, ('orange', 'blue', 'yellow'))
    if order is None:
        return {'phase': 'three cups or camera order unresolved', 'placements': 0}
    frames = lambda: order_frames(raw(), cal, order)
    if any((p := stereo_point(frames(), cal, c, z_min=.751, z_max=.853)) is None
           or p['stereo_gap_m'] > .018 for c in HEIGHT):
        return {'phase': 'ambiguous cup layout', 'placements': 0}
    yield from op.wait(12)
    starts = {color: stereo_point(frames(), cal, color, z_min=0.751, z_max=0.853) for color in HEIGHT}
    if not all(starts.values()):
        return {'phase': 'initial cup lost', 'placements': 0}
    # Resolve blue against the upper silhouette in both views before the
    # hand covers it. Require a distinct source and an upright table layout.
    blue = starts['blue']['xyz']
    rim, metrics = locate_rim(frames(), cal, blue[:2])
    if (rim is None or np.linalg.norm(rim-blue[:2]) > .014
            or not .808 < metrics['height_m'] < .855
            or min(np.linalg.norm(blue[:2] - starts[c]['xyz'][:2])
                   for c in ('orange', 'yellow')) < .11):
        return {'phase': 'blue opening unresolved', 'placements': 0}
    destination = starts['orange']['xyz'][:2]
    lower = _lower_axis(frames(), cal, 'orange', np.r_[destination, .750])
    if lower is not None:
        destination = .2*destination + .8*lower
    rotation = op.down_rotation(np.array([0.0, 1.0, 0.0]))
    report = {'placements': 0, 'stack_xy': destination.tolist()}
    rim_z = 0.756 + HEIGHT['orange']
    for color in ('blue', 'yellow'):
        initial = starts[color]['xyz']
        current = stereo_point(frames(), cal, color, z_min=0.751, z_max=0.852, near=initial) or starts[color]
        center = .65*current['xyz'][:2]+.35*rim if color == 'blue' else current['xyz'][:2]
        lip = np.r_[center, .75 + HEIGHT[color]]
        print('Cup entry', color, center.round(5), destination.round(5), flush=True)
        hover = lip + [0.0, 0.0, 0.152]
        if (yield from op.go(hover, rotation, tol=.01, limit=120)) > .013:
            return {**report, 'phase': f'{color} hover failed'}
        # Close above the cup. Open pads straddle the rim poorly when
        # its outside diameter is close to the full gripper aperture.
        op.grip = 1.0
        yield np.repeat(op.hold(), 7, axis=0)
        if op.measured_grip < .80:
            return {**report, 'phase': f'{color} closed entry unavailable'}
        depth = op.site()[2, 3] - op.finger_bottom()
        pick = lip + [0., 0., depth - (.030 if color == "blue" else .023)]
        if (yield from op.go(pick, rotation, tol=0.005, limit=110)) > 0.013:
            return {**report, 'phase': f'{color} approach failed'}
        if np.linalg.norm(op.site()[:3, 3]-pick) > .005:
            return {**report, 'phase': f'{color} entry off center'}
        if not (yield from _inside_grasp(op, pick, rotation, color)):
            return {**report, 'phase': f'{color} inner grasp unconfirmed'}
        origin = op.site()[:3, 3].copy()
        lifted = pick + [0., 0., .145]
        if not (yield from _stroke(op, lifted, rotation, 21)) or not _engaged(op):
            return {**report, 'phase': f'{color} lift grip lost'}
        tool = op.site()[:3, 3].copy()
        prediction = current['xyz'] + tool - origin
        held = stereo_point(frames(), cal, color, z_min=0.87, z_max=1.03, near=prediction)
        if held is None:
            held = observed_near_tool(frames(), cal, color, prediction)
        if held is None:
            return {**report, 'phase': f'{color} lift not visible'}
        offset = tool - held['xyz']
        place = np.r_[destination + offset[:2], tool[2]]
        if np.linalg.norm(offset[:2]) > .042:
            return {**report, 'phase': f'{color} lift off center'}
        # Shorter final strokes reduce acceleration about the pad axis.
        start_xy = tool[:2].copy()
        for frac in ((.5, .75, 1.) if color == 'blue' else (1.,)):
            goal = np.r_[start_xy + frac*(place[:2]-start_xy), tool[2]]
            if not (yield from _stroke(op, goal, rotation, 28)) or not _engaged(op):
                return {**report, 'phase': f'{color} carry grip lost'}
            predicted = goal-offset
            carried = stereo_point(frames(), cal, color, z_min=.87, z_max=1.03, near=predicted)
            if carried is None:
                carried = observed_near_tool(frames(), cal, color, predicted)
            if carried is None or np.linalg.norm(carried['xyz']-predicted) > .052:
                return {**report, 'phase': f'{color} carry not visible'}
            drift = predicted-carried['xyz']
            print("Cup carry", color, frac, drift.round(5), round(op.measured_grip,4), flush=True)
        # At clearance the cameras can see the lower wall of the cup.
        # Extrapolate toward its base using the measured grip center.
        tool = op.site()[:3, 3]
        geometry_offset = pick[2] - .75
        axis = _lower_axis(frames(), cal, color, tool - [0., 0., geometry_offset])
        if axis is not None:
            correction = np.clip(1.35*(tool[:2] - axis), -.010, .010)
        elif 'stereo_gap_m' in carried:
            correction = np.clip(tool[:2] - carried['xyz'][:2], -.004, .004)
        else:
            correction = np.zeros(2)
        place[:2] = destination + correction
        print("Cup base correction", color, axis is not None, correction.round(5), flush=True)
        if color == 'blue':
            geometry_offset = yield from _align_blue(op, frames, cal, rotation, destination,
                                                     place, geometry_offset)
            if geometry_offset is None:
                return {**report, 'phase': 'blue clearance or alignment unresolved'}
        # Descend vertically and leave only a short free drop. Keep the
        # hand above the receiving base even with grip-depth uncertainty.
        release_height = .768 if color == 'blue' else .777
        for height in (rim_z - .018, release_height):
            target = np.r_[place[:2], height + geometry_offset]
            if not (yield from _stroke(op, target, rotation, 15)) or not _engaged(op):
                return {**report, 'phase': f'{color} supported descent interrupted'}
        yield np.repeat(op.hold(), 6, axis=0)
        if not _engaged(op):
            return {**report, 'phase': f'{color} lost before release'}
        release = op.site()[:3, 3].copy()
        if color == 'blue' and np.linalg.norm(release - target) >= .009:
            return {**report, 'phase': 'blue support pose drifted'}
        print("Cup release", color, release.round(5), round(op.measured_grip,4), flush=True)
        # Release inwards and leave vertically before crossing the rim.
        closing = np.repeat(op.hold(), 12, axis=0)
        closing[:, 7] = np.interp(np.arange(12), [0, 4], [op.measured_grip, 1.])
        op.grip = 1.0
        yield closing
        if op.measured_grip < .80:
            return {**report, 'phase': f'{color} release unconfirmed'}
        if not (yield from _stroke(op, release + [0., 0., .125], rotation, 15, tol=.009)):
            return {**report, 'phase': f'{color} withdrawal blocked'}
        yield np.repeat(op.hold(), 4, axis=0)
        placed = stereo_point(frames(), cal, color, z_min=0.751, z_max=0.935, near=np.r_[destination, rim_z - 0.025])
        if placed is None or np.linalg.norm(placed['xyz'][:2] - destination) > 0.041:
            return {**report, 'phase': f'{color} nest not visually verified'}
        # A nested rim is partially hidden by the outer wall.
        destination = destination + np.clip(.25*(placed['xyz'][:2] - destination), -.002, .002)
        rim_z = max(rim_z, 0.764 + HEIGHT[color])
        report['placements'] += 1
    return {**report, 'phase': 'cups visually aligned'}
