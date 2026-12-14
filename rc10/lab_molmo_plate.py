"""Far-rim flip using calibrated shoulder silhouettes and measured grip feedback."""
import cv2
from scipy.spatial.transform import Rotation
import numpy as np
from scipy.optimize import least_squares

from lab_skills import project

TABLE = .750
# At a 40 mm setback the low fingertip and the rim share a JPEG block
# on the steep shoulder. Another 35 mm buys about five pixels of separation.
INSPECTION_SETBACK = .075
UP = np.array([0., 0., 1.])
norm = np.linalg.norm


def outline(rgb):
    h, s, v = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
    mask = ((h < 8) | (h > 165)) & (s > 112) & (v > 38)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    candidates = []
    for i in range(1, n):
        x, y, w, height, area = stats[i]
        if x >= 90 and x+w <= 534 and 440 <= area <= 13000:
            candidates.append(i)
    if len(candidates) != 1:
        raise ValueError("plate segmentation ambiguous")
    y, x = np.where(labels == candidates[0])
    return np.c_[x, y].astype(float)


def triangulate(views, pixels, tolerance=.018):
    rays = []
    for (rgb, camera), point in zip(views, pixels, strict=True):
        h, w = rgb.shape[:2]
        f = h / (2*np.tan(np.deg2rad(camera["vertical_fov_deg"])/2))
        m = np.asarray(camera["camera_to_world"])
        rays.append((m[:3, 3], m[:3, :3] @ np.r_[point - [(w-1)/2, (h-1)/2], f]))
    (a, u), (b, v) = rays
    t, s = np.linalg.lstsq(np.c_[u, -v], b-a, rcond=None)[0]
    p, q = a+t*u, b+s*v
    center = (p+q)/2
    if (min(t, s) <= 0 or norm(p-q) > tolerance or
            not (.26 < center[0] < .81 and abs(center[1]) < .46)):
        raise ValueError("inconsistent shoulder rays")
    return center


def plate_fit(views, *, support=False):
    # Fit the projected support of the raised rim, accounting for perspective.
    angles = np.arange(96)*2*np.pi/96
    ring = np.c_[np.cos(angles), np.sin(angles), np.zeros_like(angles)]
    directions = ring[::4, :2].T
    masks = [outline(rgb) for rgb, _ in views]
    seed = triangulate(views, [p.mean(0) for p in masks], .04)
    outlines = [(p @ directions).max(0)+.5 for p in masks]

    def error(params, floor=TABLE):
        x, y, radius, height = params
        rim = [x, y, floor+height] + radius*ring
        foot = [x, y, floor] + .63*radius*ring
        points = np.vstack((rim, foot))
        return np.concatenate([(project(points, rgb, cam) @ directions).max(0)-obs
                               for (rgb, cam), obs in zip(views, outlines)])

    fit = least_squares(error, np.r_[seed[:2], .125, .022], loss="soft_l1",
                        bounds=([.20, -.50, .085, .012], [.85, .50, .17, .040]), max_nfev=25)
    x, y, radius, height = fit.x
    if (not fit.success or np.median(abs(fit.fun)) > 2.4 or
            np.max(abs(fit.fun)) > 7 or not .095 < radius < .152 or
            not .31 < x < .60 or abs(y) > .37):
        raise ValueError("plate outline inconsistent")
    center = np.array([x, y, TABLE+height])
    if not support:
        return center, radius

    # Keep the original bounded fit as an identity check. It can saturate at
    # 40 mm. Triangulate the mask centroids separately from that fitted lip.
    from lab_start_geometry import _molmo_base
    mounts = [_molmo_base(rgb, i) for i, (rgb, _) in enumerate(views)]
    if mounts not in ([0, 0], [1, 1]):
        raise ValueError("unmatched plate cameras")
    profile = mounts[0]
    # Effective centroid above the support in each calibrated rig. The
    # second datum uses the observed outside stop minus the pad projection.
    floor = float(seed[2]) - (.0145, .0030)[profile]
    if not TABLE-.002 < floor < TABLE+.018:
        raise ValueError("unsupported plate elevation")
    # At home also require a rigid 25.5 mm lip above a floating plane.
    # This rejects correspondences assembled from different plate positions.
    # Keep the original stereo XY/radius for the previously tested roll.
    def rigid(params):
        return error([*params[:3], .0255], params[3])
    free = least_squares(rigid, [x, y, radius, seed[2]-.0145],
                         loss="soft_l1", max_nfev=25)
    # The second rig's apparent lower contour and support differ from the
    # first. Its vertical offset is calibrated from the same stopped pad.
    projected_floor = free.x[3] + (0., .0124)[profile]
    if (not free.success or np.mean(abs(free.fun)) > (.55, 1.6)[profile]
            or np.max(abs(free.fun)) > (1.65, 4.5)[profile]
            or abs(projected_floor-floor) > .002
            or norm(free.x[:2]-center[:2]) > .003 or abs(free.x[2]-radius) > .002):
        raise ValueError("plate and support disagree")
    return center, radius, floor, profile


def check_table(views, floor, profile):
    """Independently check the two worktop edges before leaving home."""
    # At 624 x 352, the far edge moves up about a quarter pixel per mm.
    # Row intercepts measured at each strip midpoint on the two mounts.
    reference = ((217.58, 224.39), (243.92, 271.69))[profile]
    datum = (TABLE, .76564)[profile]
    for i, (rgb, _) in enumerate(views):
        x = np.arange(460, 552) if i else np.arange(82, 280)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(float)
        y = 175 + np.argmax(gray[175:290, x] > 165, axis=0)
        lower, upper = gray[y-1, x], gray[y, x]
        if np.any((y == 175) | (upper <= lower)):
            raise ValueError("missing worktop edge")
        edge = y-1 + (165-lower)/(upper-lower)
        expected = reference[i] - (240., 260.)[i]*(floor-datum)
        slope = np.polyfit(x-x.mean(), edge, 1)[0]
        if (abs(edge.mean()-expected) > 1. or
                np.std(edge-slope*(x-x.mean())) > .55):
            raise ValueError("worktop height inconsistent")


def camera_pair_from_operator(op):
    from lab_start_geometry import recorded_room
    match = recorded_room(op.shoulder_images)
    if not match or match[0] != "molmo":
        raise ValueError("unrecognized room")
    pair = op.shoulder_images[::-1] if match[1] else op.shoulder_images
    return list(zip(pair, op.calibration.values(), strict=True))


def move(op, target, rotation, stride=.02, tol=.003, limit=72):
    for _ in range(limit):
        pose = op.site()
        delta = target - pose[:3, 3]
        gap = norm(delta)
        if gap < tol and norm(pose[:3, :3]-rotation) < .045:
            return
        if op.ik_fail_run >= 4:
            break
        yield from op.step(pose[:3, 3]+delta*min(1., stride/max(gap, 1.e-7)), rotation)
    raise ValueError(f"pose residual {gap:.4f} m")


def entry(op, center, radius, heading):
    inward = np.array([np.cos(heading), np.sin(heading), 0.])
    axis = np.cross(UP, inward)
    rot = Rotation.from_rotvec(-axis*np.deg2rad(60)).as_matrix() @ op.down_rotation(inward)
    edge = center - radius*inward
    target = edge - .005*inward
    target[2] = TABLE + .031
    return inward, axis, rot, target


def wrist_matches(images, reverse, wrist):
    """Confirm a Molmo home view after the parent's positive two-shoulder match."""
    from lab_start_geometry import _molmo_base
    pair = images[::-1] if reverse else images
    profiles = [_molmo_base(rgb, side) for side, rgb in enumerate(pair)]
    gray = cv2.cvtColor(wrist, cv2.COLOR_RGB2GRAY)
    fingers = (gray[213:245, 274:286], gray[214:242, 480:497])
    if any(np.mean(part < 50) < .92 for part in fingers):
        return False
    # One partial red dish above the open fingers, not a featureless wrist.
    h, s, v = cv2.split(cv2.cvtColor(wrist, cv2.COLOR_RGB2HSV))
    red = (((h < 8) | (h > 165)) & (s > 112) & (v > 38)).astype(np.uint8)
    regions = [box for box in cv2.connectedComponentsWithStats(red)[2][1:] if box[4] > 300]
    if len(regions) != 1:
        return False
    x, y, width, height, area = regions[0]
    if not (55 < x < 170 and y < 5 and 130 < width < 205
            and 75 < height < 155 and 9500 < area < 21000):
        return False
    gap = gray[193:259, 316:451]
    level = wrist[235:, 205:420].mean()
    if profiles == [1, 1]:
        return level < 60 and np.mean(gap < 50) > .78
    # The second calibrated camera mount sees the table between the
    # same dark fingertips. Require a matching palm AND worktop edge.
    palm = gray[313:345, 295:447]
    edge = gray[180:284, 5:60]
    return (profiles == [0, 0] and 80 < level < 110 and np.mean(gap > 230) > .95
            and np.mean(palm < 50) > .93 and 55 < edge.mean() < 90)


def check_dish(views, center, radius):
    # A red annulus can fit even with utensils or another object on the dish.
    # Check the interior of each connected silhouette before any command.
    x, y, z = center
    if not (.119 < radius < .136 and .771 < z <= .790 and
            .37 < x < .50 and -.34 < y < -.20):
        raise ValueError("unconfirmed rim geometry")
    for image, _ in views:
        pixels = outline(image).astype(np.int32)
        mask = np.zeros(image.shape[:2], np.uint8)
        cv2.fillConvexPoly(mask, cv2.convexHull(pixels), 1)
        interior = cv2.erode(mask, np.ones((5, 5), np.uint8))
        interior[pixels[:, 1], pixels[:, 0]] = 0
        if interior.sum() > 8:
            raise ValueError("unresolved plate interior")


def free_pad(op):
    if op.ik_fail_run or abs(op.measured_grip-.803) > .009:
        raise ValueError("outside descent lost")


def stage(op, center, radius, outside, rot, floor, profile):
    """Approach a free-space waypoint. Never use a loaded pad as a slide."""
    free_pad(op)
    for command in move(op, outside, rot, stride=.010, tol=.0015):
        yield command
        free_pad(op)
    # Settle once on target. Require a second free grip and an independent
    # stereo estimate before translating along the rim insertion vector.
    yield from op.step(outside, rot)
    free_pad(op)
    pose = op.site()
    if norm(pose[:3, 3]-outside) >= .0015 or norm(pose[:3, :3]-rot) >= .015:
        raise ValueError("outside waypoint obstructed")
    live, size, support, mount = plate_fit(camera_pair_from_operator(op), support=True)
    if (mount != profile or abs(support-floor) > .002
            or norm(live[:2]-center[:2]) > .004 or abs(live[2]-center[2]) > .004
            or abs(size-radius) > .003):
        raise ValueError("plate moved or entry obstructed")
    print("Plate clearance mm", round(1000*(pose[2, 3]-support), 3),
          "grip", round(op.measured_grip, 6), flush=True)


def pivot(center, radius, grasp, inward, axis, rot, deg, support):
    # The plate rocks over the bottom of its foot onto the far edge.
    foot = center + .635*radius*inward
    foot[2] = support
    opposite = center + radius*inward
    angle = np.arctan2(center[2]-support, .365*radius)
    switch = Rotation.from_rotvec(axis*angle)
    delta = Rotation.from_rotvec(axis*np.deg2rad(deg))
    if np.deg2rad(deg) <= angle:
        point = foot + delta.apply(grasp-foot)
    else:
        point = foot + switch.apply(opposite-foot) + delta.apply(grasp-opposite)
    # Let the rim clear the table before translating it. Move back toward
    # the center while the gripper passes through vertical. This keeps the
    # upper wrist away from the second shoulder's wall sample.
    progress = float(np.clip((deg-36.)/74., 0., 1.))
    shift = np.array([.5*radius, np.clip(-center[1], 0., 1.9*radius), 0.])
    point += progress**2 * (3.-2.*progress) * shift
    lift = min((deg-32.)/16., (120.-deg)/16.)
    point += .125*radius * np.clip(lift, 0., 1.) * UP
    # Keep rotating the pinch past vertical so gravity can finish the flip.
    return point, delta.as_matrix() @ rot


def turn_plate(op, views):
    center, radius, support, profile = plate_fit(views, support=True)
    check_dish(views, center, radius)
    check_table(views, support, profile)
    inward, axis, rot, target = entry(op, center, radius, np.deg2rad(-135.))
    outside = target-INSPECTION_SETBACK*inward
    print("Plate fit", center.round(5), round(float(radius), 5),
          "support", round(support, 6), flush=True)
    op.grip = .80
    # The high approach is unchanged. Set the lower waypoint and the
    # entire roll relative to the measured plane before starting descent.
    yield from move(op, target-.040*inward+.115*UP, rot, stride=.025, tol=.006)
    target[2] = outside[2] = support + .031
    yield from stage(op, center, radius, outside, rot, support, profile)
    for command in move(op, target, rot, stride=.004, tol=.002):
        yield command
        free_pad(op)
    center = center.copy()
    center[2] = support + .0255
    op.grip = 1.
    yield from op.wait(6,rot)
    captured = op.site()[:3,3].copy()
    pinch = op.measured_grip
    if (op.ik_fail_run or norm(captured-target) >= .003
            or norm(op.site()[:3, :3]-rot) >= .045 or not .86 < pinch < .99):
        raise ValueError("plate pinch unconfirmed")
    print("Plate entry", captured.round(5), round(op.measured_grip,4), flush=True)
    for deg in np.arange(2,117,2):
        xyz, orientation = pivot(center, radius, captured, inward, axis, rot, deg, support)
        yield from op.step(xyz, orientation)
        if (op.ik_fail_run or not .82 < op.measured_grip < .995
                or abs(op.measured_grip-pinch) > .03):
            raise ValueError("plate rim grasp unconfirmed")
        pose = op.site()
        if norm(pose[:3,3]-xyz) > .016 or norm(pose[:3,:3]-orientation) > .10:
            raise ValueError(f"plate path lost at {deg} degrees")
    print("Plate opening", deg, round(op.measured_grip, 4), flush=True)
    # Unload the rim in the achieved pose. Withdraw only once the measured
    # finger separation confirms the pinch is open.
    op.grip = .48
    yield from op.wait(4,orientation)
    if op.measured_grip > .65:
        raise ValueError("plate opening blocked")
    yield from op.go(op.site()[:3,3]+.085*UP,orientation,limit=25)
    return {'phase':'released'}
