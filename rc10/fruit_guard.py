"""Pre-motion consistency checks for the shared citrus table at the open home pose."""

import cv2
import numpy as np

from robolab_last import controller as limes
from robolab_twofruit import controller as lemons


PROMPTS = (limes.LIMES, lemons.PROMPT)
HOME = np.pi * np.array([0., -.2, 0., -.8, 0., .6, 0.])
GREEN = ((31, 55, 50), (77, 255, 255))
YELLOW = ((23, 128, 100), (43, 255, 255))
ORANGE = ((9, 100, 140), (22, 255, 255))


def background(pair):
    """Both shoulders must see the same surroundings. Either room fits either goal."""
    votes = []
    for i, bgr in enumerate(pair):
        # Existing low-resolution room calibrations differ around the distant desk.
        # A global average lets contradictory foreground silhouettes cancel out.
        a = limes.reference("room", i)
        b = lemons.reference("room", i)
        cells = cv2.absdiff(a, b).max(axis=2) > 20
        seen = lemons.backdrop(bgr)
        errors = [cv2.absdiff(seen, ref)[cells].mean() for ref in (a, b)]
        if not (min(errors) < 20 and abs(errors[0] - errors[1]) > 12):
            raise ValueError("Unresolved room landmarks")
        votes.append(errors[0] < errors[1])
    if votes[0] != votes[1]:
        raise ValueError("Shoulders disagree on room landmarks")
    return votes[0]


def green_fraction(hue):
    # Soft fraction of green pixels on the same pair of
    # limes. Interpolate over three OpenCV hue bins to reduce JPEG rounding.
    return float(np.clip((hue.astype(float) - 37.) / 3., 0., 1.).mean())


def wrist_blob(hsv, point, bounds):
    # Local projection of the fruit plane at home, in 1280 x 720 pixels.
    # The orange sits higher on the plate and shows more parallax.
    x, y, _ = point
    uv = np.array([690 + 1580*y, -300 + 1550*x])
    if bounds == ORANGE:
        uv += [10, 16]
    u, v = np.rint(uv).astype(int)
    patch = hsv[v-85:v+85, u-85:u+85]
    if patch.shape != (170, 170, 3):
        raise ValueError("Fruit outside wrist view")
    mask = cv2.inRange(patch, *bounds)
    _, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
    lo, hi = (8000, 16500) if bounds == ORANGE else (3200, 9500)
    candidates = [i for i in range(1, len(stats))
                  if lo < stats[i, cv2.CC_STAT_AREA] < hi and np.linalg.norm(centers[i] - 85) < 20]
    if len(candidates) != 1:
        raise ValueError("Wrist disagrees with fruit position or size")
    return patch[:, :, 0][labels == candidates[0]]


def check_wrist(rgb, marks, right):
    hsv = cv2.cvtColor(cv2.resize(rgb, (1280, 720)), cv2.COLOR_RGB2HSV)
    for key in ("near", "far"):
        wrist_blob(hsv, marks[key], YELLOW)
    wrist_blob(hsv, marks["orange"], ORANGE)
    hues = [wrist_blob(hsv, marks[k], GREEN) for k in ("front", "rear")]
    # The left shoulder's spatula hides most of the limes. Compare the
    # unobstructed right-hand pair with the two corresponding wrist blobs.
    right_hsv = cv2.cvtColor(right[340:465, 430:555], cv2.COLOR_BGR2HSV)
    seen = right_hsv[:, :, 0][cv2.inRange(right_hsv, *GREEN) != 0]
    if not len(seen) or abs(green_fraction(seen) - green_fraction(np.concatenate(hues))) >= .30:
        raise ValueError("Inconsistent lime color across cameras")


def stereo(pair):
    """Require the same physical landmarks for either instruction."""
    marks = {}
    for name in ("plate", "orange"):
        pixels = [lemons.peak(pair, name, i)[0] for i in range(2)]
        marks[name] = lemons.fit(pixels, lemons.FEATURES[name][0])
    if abs(marks["plate"][2] - .026) > .003:
        raise ValueError("Inconsistent stereo plate height")
    # Each camera sees the nearer lemon below the farther one. The green
    # pair also needs left-view support at the projected front lime.
    yellow = [lemons.yellow(im, i) for i, im in enumerate(pair)]
    for j, key in enumerate(("near", "far")):
        marks[key] = lemons.fit([view[j][0] for view in yellow], .024)
    marks["front"], marks["rear"], _, _ = limes.citrus(pair)
    return marks


def check(session, ordered, obs, keys):
    """Run before the hold and again on the actual settled observation."""
    from cup_blue_gate import camera  # existing shape, dtype and JPEG checks

    grip = np.asarray(obs[keys.GRIPPER_POSITION])
    if (np.max(np.abs(session.q - HOME)) > .05 or grip.size != 1
            or grip.dtype.kind not in "iuf" or not -.05 <= grip.item() <= .05):
        raise ValueError("Expected an open home pose")
    if camera(obs[keys.EXTERIOR]).shape != camera(obs[keys.EXTERIOR_2]).shape:
        raise ValueError("Mismatched shoulder sizes")
    _, reversed_pair = limes.shoulders(ordered)
    if reversed_pair:
        raise ValueError("Shoulder order changed during setup")
    pair = [cv2.cvtColor(im, cv2.COLOR_RGB2BGR) for im in ordered]
    room = background(pair)
    marks = stereo(pair)
    has_wrist = keys.WRIST in obs
    if has_wrist:
        check_wrist(camera(obs[keys.WRIST]), marks, pair[1])

    # A two-shoulder recording may omit the wrist throughout. Do not lose
    # a camera or switch to another coherent table during the four hold rows.
    prior = getattr(session, "_fruit_setup", None)
    if prior is None:
        session._fruit_setup = room, has_wrist, marks
    else:
        old_room, old_wrist, old_marks = prior
        if (room, has_wrist) != (old_room, old_wrist):
            raise ValueError("Fruit scene changed during setup")
        for key, point in marks.items():
            limit = .008 if key in ("plate", "orange") else .016
            if np.linalg.norm(np.subtract(point, old_marks[key])) >= limit:
                raise ValueError("Fruit layout changed during setup")
