"""Opt-in screwdriver extraction and controlled lay-down from stereo and arm feedback."""
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from lab_start_geometry import ARM_Z, camera_pair, recorded_room
from lab_remaining_vision import TABLE, UP, components, norm, triangulate, unique
from lab_molmo_book import move
from lab_skills import project

PROMPT = "pick up the screwdriver from the cup and put it on the table"


def _blue(rgb):
    h, s, v = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
    return (h > 88) & (h < 128) & (s > 67) & (v > 22)


def _observe(rgb):
    blue = unique([p for p in components(_blue(rgb), 180, 3350)
                   if .56 < np.ptp(p[:, 0]) / max(np.ptp(p[:, 1]), 1) < 1.38], "cup")
    w = np.ptp(blue[:, 0]) + 1
    center = blue.mean(0)
    if not 16 <= w <= 62 or not .53 < len(blue) / w**2 < 1.56:
        raise ValueError("cup profile")
    # Fit the thin part above the lip, ignoring JPEG gaps in its highlight.
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    y, x = np.indices(gray.shape)
    u, v = center
    roi = (abs(x-u) < 1.65*w) & (y > v-2.45*w) & (y < v-.85*w)
    # A dark wall bleeds into a one-pixel shaft under JPEG. Segment its
    # core relative to the background, keeping the bright-wall limit.
    threshold = min(64., np.median(gray[roi])-18.)
    dark = (gray < threshold) & (np.ptp(rgb, axis=2) < 40)
    rows, cols = np.where(dark & roi)
    if len(cols) < .48*w or len(cols) > 4*w or not .37*w < np.ptp(rows) < 1.37*w:
        raise ValueError("exposed shaft missing")
    slope, offset = np.polyfit(rows, cols, 1)
    residual = abs(cols - (rows*slope + offset))
    if (abs(slope) > 1.25 or np.quantile(residual, .95) > max(1.7, .066*w)
            or len(np.unique(rows)) < .61*np.ptp(rows)):
        raise ValueError("shaft ambiguous")
    top = rows.min()
    return center, np.array([slope*top+offset, top]), w, gray


def locate(views, wrist, camera):
    detections = [_observe(rgb) for rgb, _ in views]
    cup = triangulate(views, [d[0] for d in detections], .016)
    tip = triangulate(views, [d[1] for d in detections], .017)
    lean = tip[:2]-cup[:2]
    reach = norm(lean)
    if not (.30 < cup[0] < .55 and -.36 < cup[1] < -.155 and .028 < cup[2]-TABLE < .058
            and .153 < tip[2]-TABLE < .215 and .045 < reach < .123):
        raise ValueError("inconsistent table, rim or tip")
    # The butt is inside the far wall. Interpolate the shaft axis down to
    # the thick collar, using a small inward offset at the cup floor.
    axis = np.r_[lean/reach, 0.]
    base = np.r_[cup[:2], TABLE+.018] - .012*axis
    collar = base + (tip-base)*(.077/(tip[2]-base[2]))
    for (rgb, cam), (_, _, width, gray) in zip(views, detections, strict=True):
        x, y = np.rint(project(collar[None], rgb, cam)[0]).astype(int)
        r = int(np.ceil(.13*width))
        patch = gray[y-r:y+r+1, x-r:x+r+1]
        if not patch.size or np.mean(patch < 53) < .39:
            raise ValueError("handle not visible at lip")
    # The wrist may crop the top of the cup. Require independent color
    # support near its calibrated projection and an open hand below it.
    xy = project(cup[None], wrist, camera)[0]
    y, x = np.nonzero(_blue(wrist))
    if (len(x) < 260 or len(x) > 7500 or norm(np.array([x.mean(), y.mean()])-xy) > 58
            or np.mean(wrist[303:340, 160:496] < 60) < .76
            or np.mean(wrist[:145] > 210) < .28):
        raise ValueError("wrist and shoulders disagree")
    return cup, axis, collar


def _held(op):
    if not .40 < op.measured_grip < .815:
        raise ValueError(f"handle grip unconfirmed {op.measured_grip:.4f}")


def lay_down(op, target, across, rot):
    """Pitch about the closing line over free space, then lower the whole handle."""
    pivot = target + .045*UP
    yield from move(op, pivot, rot, stride=.008)
    # The exposed shaft rises about 60 degrees from horizontal. Preserve
    # the pinch and turn in small increments, keeping the wrist off the table.
    for angle in np.linspace(0., np.pi/3, 25)[1:]:
        level = Rotation.from_rotvec(angle*across).as_matrix() @ rot
        yield from op.step(pivot, level)
        _held(op)
        if norm(op.site()[:3, 3]-pivot) > .022:
            raise ValueError("lay-down pivot drift")
    yield from move(op, pivot, level, tol=.002)
    # Account for the offset between the pinched handle and the arm site.
    # Leave room for the lower edge of the pitched, closed pads.
    seat = np.r_[target[:2], TABLE+.0235]
    yield from move(op, seat+.022*UP, level, stride=.007)
    yield from move(op, seat, level, stride=.002, tol=.001)
    _held(op)
    # Bleed off clamping force in place. Never rake a pad over the tool.
    for grip in (.78, .62, 0.):
        op.grip = grip
        yield from op.wait(1, level)
    yield from op.wait(3, level)
    if op.measured_grip > .085:
        raise ValueError("blocked release")
    yield from move(op, seat+.132*UP, level, stride=.012)


def transfer(op, cup, axis, collar):
    # Close across the lean and pitch the palm away from the protruding shaft.
    across = np.cross(UP, axis)
    rot = Rotation.from_rotvec(-.18*across).as_matrix() @ op.down_rotation(across)
    grasp = collar + .009*UP - .002*axis
    yield from move(op, grasp+.132*UP, rot, stride=.025, tol=.005)
    yield from move(op, grasp+.024*UP, rot, stride=.012)
    yield from move(op, grasp, rot, stride=.004, tol=.0016)
    for i in range(1, 10):
        op.grip = i/9.
        yield from op.step(grasp, rot)
    yield from op.wait(3, rot)
    _held(op)
    pick = op.site()[:3, 3].copy()
    yield from move(op, pick+.116*UP, rot, stride=.009)
    _held(op)
    # The entire pitching plane stays to one side of the cup.
    direction = across if across[1] > 0 else -across
    target = np.r_[cup[:2], pick[2]] + .166*direction
    yield from move(op, target+.116*UP, rot, stride=.014)
    _held(op)
    yield from lay_down(op, target, across, rot)
    while True:
        yield op.hold()


def bind(router, *, enabled=False):
    """Return a session-local wrapper. No mutation of the parent route tables."""
    previous = router.infer
    if not enabled:
        return previous
    policy, keys = router.policy, router.keys
    if PROMPT in router.ROUTES or PROMPT in policy.ROUTES:
        raise ValueError("screwdriver prompt already claimed")

    def infer(owner, obs):
        state = getattr(owner, "_toolseat", None)
        prompt = router.normalize(obs.get(keys.PROMPT, ""))
        if state is None and prompt != PROMPT:
            return previous(owner, obs)
        if getattr(owner, "_lab_fallback", False):
            return policy.original_infer(owner, obs)
        try:
            if prompt != PROMPT or (state is None and getattr(owner, "_queries", 0)):
                raise ValueError("session changed")
            cfg = policy.CALIBRATION["marker_beside"]
            op = policy.ObservationOperator(cfg) if state is None else state[0]
            op.update(obs)
            room = recorded_room(op.shoulder_images)
            if (not room or room[0] != "molmo" or (state is not None and room != state[1])
                    or np.any(op.q < policy.LOWER-.005) or np.any(op.q > policy.UPPER+.005)
                    or not -.02 <= op.measured_grip <= 1.02):
                raise ValueError("invalid view or arm")
            if state is None:
                op.base[2, 3] = ARM_Z
                if op.measured_grip > .10 or op.site()[2, 3] < TABLE+.28:
                    raise ValueError("unsafe entry")
                pair = op.shoulder_images[::-1] if room[1] else op.shoulder_images
                views = list(zip(pair, camera_pair(op.calibration).values(), strict=True))
                wrist = dict(camera_to_world=op.site() @ cfg["wrist_mount"],
                             vertical_fov_deg=cfg["wrist_fov"])
                geometry = locate(views, op.wrist_image, wrist)
                print("Toolseat fit", *(p.round(5) for p in geometry), flush=True)
                state = (op, room, transfer(op, *geometry))
            action = next(state[2])
            if not np.isfinite(action).all() or op.ik_fail_run:
                raise ValueError("IK")
        except (*router.RECOVERABLE, StopIteration, OverflowError) as error:
            print("Toolseat defer", str(error), flush=True)
            owner._lab_fallback = True
            return policy.original_infer(owner, obs)
        owner._toolseat = state
        owner._queries += 1
        return {keys.ACTION: action}

    return infer
