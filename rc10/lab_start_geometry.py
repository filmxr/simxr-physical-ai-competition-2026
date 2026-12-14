"""Experimental stereo calibration for the tabletop stack route."""
import json
from pathlib import Path

import cv2
import numpy as np

from lab_camera_policy import order_frames, shoulder_order, stereo_point

CAMERAS = {name: json.loads((Path(__file__).parent / f"{name}-cameras.json").read_text())
           for name in ("molmo", "robolab")}
# The reference bench uses table z=.75. The recorded table is estimated at .091 m above the arm base.
ARM_Z = .659


def lift_shadows(rgb):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    # Preserve hue and saturation. Make the dark faces of the cubes observable.
    hsv[:, :, 2] = cv2.LUT(hsv[:, :, 2], VALUE_LUT)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


VALUE_LUT = np.rint(255 * np.sqrt(np.arange(256) / 255)).astype(np.uint8)


def camera_pair(views, scene="molmo"):
    result = {}
    for view, spec in zip(views, CAMERAS[scene].values(), strict=True):
        pose = np.asarray(spec["camera_to_arm"]).copy()
        pose[2, 3] += ARM_Z
        result[view] = {"camera_to_world": pose, "vertical_fov_deg": spec["vertical_fov_deg"]}
    return result


def locate_stack(images, views, scene="molmo"):
    cameras = camera_pair(views, scene)
    frames = {name: lift_shadows(img) for name, img in zip(views, images, strict=True)}
    order = shoulder_order(frames, cameras, ("orange", "green"))
    if order is None:
        return None
    mapped = order_frames(frames, cameras, order)
    detections = {}
    for color in ("orange", "green"):
        point = stereo_point(mapped, cameras, color, z_min=.743, z_max=.785)
        if point is None or point["stereo_gap_m"] > .018:
            return None
        detections[color] = point
    return order, detections


def background_features(image):
    small = cv2.resize(image, (12, 8), interpolation=cv2.INTER_AREA).astype(np.float32)
    return small[:5, [0, 1, 10, 11], :].reshape(-1)


def match_background(images, upper_only=False):
    """Match the two observed room backgrounds; never read task or episode metadata."""
    references = json.loads((Path(__file__).parent / "backgrounds.json").read_text())
    observed = np.asarray([background_features(rgb) for rgb in images])
    matches = []
    for scene, pair in references.items():
        expected = np.asarray(pair)
        for reverse in (False, True):
            ordered = observed[::-1] if reverse else observed
            delta = abs(expected - ordered)
            error = float(np.mean(delta[:,:24] if upper_only else delta))
            matches.append((error, scene.split("_")[0], reverse))
    best = min(matches)
    second = min(row for row in matches if row[1:] != best[1:])
    if best[0] > 28 or second[0] - best[0] < 8:
        return None
    return best[1], best[2]


def translate_block(operator, views, reverse):
    """Move a tabletop block with one exterior view if the other view is occluded."""
    from lab_camera_policy import locate_on_plane, observed_near_tool
    from lab_skills import TABLE
    # Camera order is determined by the room background before approaching.
    def frames():
        pair = list(operator.last_obs.values())[:2]
        return dict(zip(views, reversed(pair) if reverse else pair))

    bounds = ((.18, .86), (-.43, .43), (.74, .80))
    point = locate_on_plane(frames(), views, "yellow", TABLE + .015, bounds)
    if point is None:
        return {"phase": "yellow block not visible on the table"}
    initial = point["xyz"]
    rotation = operator.down_rotation(np.array([0., 1., 0.]))
    yield from operator.go(initial + [0, 0, .13], rotation)
    depth = operator.site()[2, 3] - operator.finger_bottom()
    pick = initial + [0, 0, depth - .006]
    error = yield from operator.go(pick, rotation, tol=.005)
    if error > .013:
        return {"phase": "yellow block outside approach tolerance"}
    operator.grip = 1.
    yield from operator.wait(15, rotation)
    yield from operator.go(pick + [0, 0, .065], rotation)
    held = observed_near_tool(frames(), views, "yellow", initial + [0, 0, .065])
    if held is None:
        return {"phase": "yellow block lift unconfirmed"}
    goal = initial + [.12, 0, 0]
    offset = operator.site()[:3, 3] - held["xyz"]
    carry = goal + offset + [0, 0, .065]
    yield from operator.go(carry, rotation)
    yield from operator.go(goal + [offset[0], offset[1], depth - .003], rotation)
    operator.grip = 0.
    yield from operator.wait(12, rotation)
    yield from operator.go(operator.site()[:3, 3] + [0, 0, .10], rotation)
    yield from operator.wait(20, rotation)
    return {"phase": "released"}


def place_outer_cup(operator, cameras, reverse):
    """Put the largest cup into the bowl before nesting the smaller cups."""
    from lab_camera_policy import observed_near_tool
    from lab_skills_extra import HEIGHT, nest_cups

    order = tuple(reversed(cameras)) if reverse else tuple(cameras)
    def frames():
        return order_frames(operator.last_obs, cameras, order)

    target = stereo_point(frames(), cameras, "red", z_min=.75, z_max=.85)
    cup = stereo_point(frames(), cameras, "orange", z_min=.75, z_max=.85)
    if target is None or cup is None:
        return {"phase": "bowl or large cup not localized"}
    destination = target["xyz"][:2]
    start = cup["xyz"]
    if np.linalg.norm(start[:2] - destination) > .040:
        rotation = operator.down_rotation(np.array([0., 1., 0.]))
        # Pinch the exposed near rim on the side facing the arm.
        radial = start[:2] - operator.world_from_armbase()[:2, 3]
        radial /= max(np.linalg.norm(radial), .01)
        tip = np.r_[start[:2] - .035 * radial, .75 + HEIGHT["orange"] - .012]
        yield from operator.go(tip + [0, 0, .13], rotation)
        depth = operator.site()[2, 3] - operator.finger_bottom()
        pick = tip + [0, 0, depth]
        if (yield from operator.go(pick, rotation, tol=.005)) > .015:
            return {"phase":"outer cup rim out of reach"}
        operator.grip = 1.
        yield from operator.wait(14, rotation)
        grasp = operator.site()[:3,3].copy()
        yield from operator.go(pick + [0, 0, .12], rotation)
        predicted=start+operator.site()[:3,3]-grasp
        held=stereo_point(frames(),cameras,"orange",z_min=start[2]+.025,z_max=1.1,near=predicted)
        if held is None or np.linalg.norm(held["xyz"]-predicted)>.075:
            held = observed_near_tool(frames(), cameras, "orange", predicted)
        if held is None:
            return {"phase":"outer cup lift unconfirmed"}
        offset = operator.site()[:3, 3] - held["xyz"]
        place = np.r_[destination + offset[:2], operator.site()[2, 3]]
        yield from operator.go(place, rotation)
        for _ in range(3):
            yield from operator.wait(4,rotation)
            expected=operator.site()[:3,3]-offset
            measured=stereo_point(frames(),cameras,"orange",z_min=.79,z_max=1.09,near=expected)
            if measured is None:break
            correction=destination-measured["xyz"][:2]
            if np.linalg.norm(correction)<.006:break
            if np.linalg.norm(correction)>.13:return {"phase":"outer cup left transfer path"}
            place=operator.site()[:3,3].copy()
            place[:2]+=.85*correction
            yield from operator.go(place,rotation,tol=.004)
        place=operator.site()[:3,3].copy()
        yield from operator.go(np.r_[place[:2], pick[2]+.012], rotation,tol=.004)
        operator.grip = 0.
        yield from operator.wait(15, rotation)
        yield from operator.go(operator.site()[:3, 3]+[0, 0, .12], rotation)
        after = stereo_point(frames(), cameras, "orange", z_min=.75, z_max=.88, near=target["xyz"])
        if after is None or np.linalg.norm(after["xyz"][:2] - destination) > .040:
            return {"phase":"outer cup not confirmed in bowl"}
    return (yield from nest_cups(operator, cameras, 1))


def background_order(images, scene):
    references = json.loads((Path(__file__).parent / "backgrounds.json").read_text())
    observed = np.asarray([background_features(rgb) for rgb in images])
    expected = np.asarray(references[scene])
    direct = np.mean(abs(expected - observed))
    swapped = np.mean(abs(expected - observed[::-1]))
    return bool(swapped < direct)


# A room match is visual evidence,
# never a simulator identifier. Apply the existing distance and separation
# limits independently to each view so one camera cannot mask a bad second.
_ROOM_VIEWS = {
    (room, index): np.asarray(view, dtype=np.float32)
    for room, pair in json.loads((Path(__file__).parent / "backgrounds.json").read_text()).items()
    for index, view in enumerate(pair)
}


# Require a match within half the distance from the reference to its
# closest solid RGB field. Brightness alone can otherwise pass for RoboLab.
def _detail_limit(view):
    pixels = view.reshape(-1, 3)
    return 0.5 * float(np.mean(abs(pixels - np.median(pixels, axis=0))))


_DETAIL_LIMITS = {key: _detail_limit(view) for key, view in _ROOM_VIEWS.items()}


def _coarse_room(images):
    if len(images) != 2:
        return None
    winners = []
    for image in images:
        features = background_features(image)
        distances = sorted((float(np.mean(abs(features - ref))), room, index)
                           for (room, index), ref in _ROOM_VIEWS.items())
        error, room, index = distances[0]
        limit = min(28, _DETAIL_LIMITS[room, index])
        if room not in {"molmo", "robolab"} or not (error < limit and distances[1][0] - error >= 8):
            return None
        winners.append((room, index))
    room, first = winners[0]
    if winners[1] == (room, 1 - first):
        return room, bool(first)
    return None


def _molmo_base(rgb, side):
    """Fixed-link projection and wall exposure, in policy.rgb's 624 x 352 coordinates."""
    if rgb.shape != (352, 624, 3) or rgb.dtype != np.uint8:
        return None
    # On the second shoulder the raised gripper crosses the upper wall.
    # Keep the same sample area in the clear strip just inside the wall seam.
    wall = rgb[4:74, 530:584] if side else rgb[18:72, 20:90]
    # The gray walls have two distinct exposures. Match them independently,
    # including the different projection of the red fitting in each rig.
    level = float(np.median(wall))
    if abs(level - 71) <= 3:
        profile = 0
        cx, cy = (53, 341) if side else (614, 305)
    elif abs(level - (94 if side else 88)) <= 5:
        profile = 1
        cx, cy = (52, 333) if side else (584, 320)
    else:
        return None
    if np.mean(np.abs(wall.astype(np.int16) - level) < 8) < .94:
        return None
    x0 = 20 if side else 550
    r, g, b = cv2.split(rgb[280:, x0:85 if side else 624].astype(np.int16))
    y, x = np.nonzero((r > 65) & (r > g + 42) & (r > b + 42))
    if not (140 <= len(x) <= 440 and 12 <= np.ptp(x) <= 26 and 12 <= np.ptp(y) <= 38
            and abs(np.median(x) + x0 - cx) <= 5 and abs(np.median(y) + 280 - cy) <= 5):
        return None
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    # Dark band below a light column, and some white tabletop in each view.
    if side:
        band, column = gray[347:352, 76:110], gray[290:318, 78:120]
    else:
        band, column = gray[cy-8:cy+3, cx-44:cx-16], gray[245:275, 533:565]
    if np.mean(band < 60) < .50 or np.median(column) < 90 or np.mean(gray[213:, 100:500] > 230) < .045:
        return None
    return profile


def recorded_room(images):
    match = _coarse_room(images)
    if len(images) != 2 or (match and match[0] == "robolab"):
        return match
    # Moving links can corrupt the outer grid cells. Each image must identify
    # one shoulder independently, even when its partner fixes the pair order.
    projections = []
    for image in images:
        candidates = [(side, profile) for side in (0, 1)
                      if (profile := _molmo_base(image, side)) is not None]
        if len(candidates) != 1:
            return None
        projections.append(candidates[0])
    (first, profile), second = projections
    if second != (1 - first, profile) or (match and match[1] != bool(first)):
        return None
    return "molmo", bool(first)
