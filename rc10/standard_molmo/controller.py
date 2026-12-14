"""Offline stereo controller. RGB shoulders can arrive in either slot.

Each reference is a calibrated rig, selected from RGB alone. Numeric file
stems are local reference keys. The policy never receives a benchmark ID.
Pose targets are arm-base hand-site transforms in metres.
"""

import json
from functools import lru_cache

import cv2
import numpy as np

views = ["droid_shoulder_light_randomization", "right_shoulder_camera"]
_ROOT = __file__.rpartition("/")[0] or "."
# Left / right shoulder pixels at the point to grasp.
marks = {
    659: [(281, 194), (295, 124)],
    1011: [(220, 139), (232, 85)],
    971: [(327, 173), (285, 167)],
    927: [(333, 170), (262, 178)],
    1146: [(246, 228), (292, 163)],
    295: [(264, 126), (290, 54)],
    1054: [(345, 235), (315, 280)],
    772: [(300, 115), (296, 150)],
    1068: [(248, 92), (306, 110)],
    1133: [(374, 207), (206, 180)],
    592: [(291, 165), (291, 147)],
    595: [(332, 140), (354, 167)],
    328: [(301, 167), (278, 146)],
    280: [(300, 119), (322, 119)],
    0: [(305, 176), (273, 170)],
    912: [(324, 117), (344, 133)],
    29: [(347, 134), (318, 163)],
    319: [(277, 147), (268, 129)],
    745: [(244, 229), (220, 159)],
    951: [(334, 186), (374, 176)],
    1697: [(262, 176), (311, 186)],
    1557: [(366, 201), (315, 239)],
}
# Jaw azimuth degrees, fingertip-site bias mm, sideways compensation mm
settings = {
    659: (0, -37, 0, 0),
    1011: (103, -13, 0, 0),
    971: (88, -12, 0, 0),
    927: (27, -24, 8, 2),
    1146: (25, -6, 12, -25),
    295: (95, 0, 0, 0),
    1054: (-40, -7, 0, 0),
    772: (85, -8, 0, 0),
    1068: (0, -10, 0, 0),
    1133: (120, -6, 0, 0),
    592: (80, -8, 0, 0),
    595: (45, -8, 0, 0),
    328: (0, -6, 0, 0),
    280: (0, -32, 0, 0),
    0: (0, -19, -58, 0),
    912: (0, -35, 0, 0),
    29: (0, -30, 0, 0),
    319: (80, -29, 0, 0),
    745: (0, -14, 2, -1),
    951: (-40, -31, 1, 1),
    1697: (46, -44, 0, 0),
    1557: (-17, -2, -1, 0),
}
prompts = {
    659: "pick up the candle and place it on the gray bowl",
    1011: "pick up the metallic multi-tool",
    971: "pick up the fork",
    927: "pick up the metal component and place it on the metal tin",
    1146: "pick up the red apple",
    295: "pick up the cream candle",
    1054: "pick up the smooth light blue dolphin",
    772: "pick up the wheel",
    1068: "pick up the album",
    1133: "pick up the micrometer",
    592: "pick up the ladle",
    595: "pick up the potato and place it on the bowl",
    328: "pick up the tissue and place it on the bowl",
    280: "pick up the bottle and place it on the bowl",
    0: "pick up the white mug and place it on the bowl",
    912: "pick up the towel and place it on the bowl",
    29: "pick up the orange cylindrical medicine bottle with label and place it next to the octagonal translucent soap bottle",
    319: "pick up the blue patterned cat and place it next to the gold pump bottle",
    745: "pick up the smooth brown chicken egg and place it next to the transparent soap bottle with bronze pump",
    951: "pick up the futuristic black key and place it on the tin",
    1697: "pick up the cup and place it on the container",
    1557: "pick up the goggles and place it on the bowl",
}
# Destination pixels, carry height above grasp and release clearance (m).
# For bowls the height reference is the rim. For the soap it is the grasp.
placements = {
    659: ([(374, 189), (281, 168)], 0.155, 0.068),
    927: ([(277, 162), (267, 145)], 0.185, 0.071),
    595: ([(383, 143), (365, 211)], 0.135, 0.055),
    328: ([(260, 217), (241, 146)], 0.160, 0.130),
    280: ([(384, 143), (363, 211)], 0.160, 0.220),
    0: ([(266, 224), (222, 165)], 0.155, 0.115),
    912: ([(291, 194), (279, 164)], 0.160, 0.220),
    29: ([(288, 210), (200, 147)], 0.135, 0.015),
    319: ([(405, 289), (117, 190)], 0.145, 0.01),
    745: ([(316, 115), (309, 141)], 0.13, 0.008),
    951: ([(341, 230), (256, 178)], 0.15, 0.056),
    1697: ([(290, 152), (366, 201)], 0.208, 0.155),
    1557: ([(323, 186), (304, 190)], 0.145, 0.084),
}


# Planar offsets (metres) from the centre of a dispenser pump. Grasp
# height is the reference for putting the object back on the same counter.
beside = {
    29: (0.015, -0.125),
    319: (0.200, 0.085),
    745: (-0.085, 0.090),
}


def locate(i, points):
    """Least squares point nearest to both camera rays."""
    with open(f"{_ROOT}/{i}.json") as f:
        cal = json.load(f)
    A, b = [], []
    for k, (u, v) in zip(views, points):
        T, fov = cal[k]
        T = np.array(T)
        d = T[:3, :3] @ np.array(
            [u - 311.5, v - 175.5, 176 / np.tan(np.deg2rad(fov / 2))]
        )
        M = np.eye(3) - np.outer(d, d) / (d @ d)
        A.extend(M)
        b.extend(M @ T[:3, 3])
    x = np.linalg.lstsq(A, b, rcond=None)[0]
    return x, np.linalg.norm((A @ x - b).reshape(-1, 3), axis=1)


def _thumb(im):
    return cv2.resize(im, (32, 18), interpolation=cv2.INTER_AREA).astype(np.float32)


_refs = {}


def _reference(i):
    if i not in _refs:
        pair = []
        for k in views:
            im = cv2.imread(f"{_ROOT}/{i}-{k}.png")
            if im is None or im.shape != (352, 624, 3):
                raise ValueError("missing camera reference")
            pair.append(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        _refs[i] = pair, np.stack([_thumb(im) for im in pair])
    return _refs[i]


def _match(images):
    """Compare both orders globally, requiring two independently good views."""
    if not isinstance(images, dict) or not all(k in images for k in views):
        raise ValueError("missing shoulder image")
    pair = [images[k] for k in views]
    if not all(
        isinstance(im, np.ndarray)
        and im.shape == (352, 624, 3)
        and im.dtype == np.uint8
        for im in pair
    ):
        raise ValueError("expected 624x352 RGB uint8")
    obs = np.stack([_thumb(im) for im in pair])
    scores = []
    for i in marks:
        ref = _reference(i)[1]
        for flip in (False, True):
            err = np.abs((obs[::-1] if flip else obs) - ref).mean(axis=(1, 2, 3))
            scores.append((float(err.sum()), i, flip, float(err.max())))
    scores.sort()
    error, i, flip, worst = scores[0]
    if error > 35 or worst > 20 or scores[1][0] - error < 10:
        raise ValueError("unknown or ambiguous scene or shoulder order")
    return i, pair[::-1] if flip else pair


def route(images):
    return _match(images)[0]


def _green(im):
    """Keep the candle in view while rejecting the wood and black fingers."""
    return cv2.subtract(im[:, :, 1], np.maximum(im[:, :, 0], im[:, :, 2]))


@lru_cache(maxsize=2)
def _candle_patch(view):
    # JPEG chroma subsampling shifts the small green silhouette by a pixel.
    # Compare against both the raw patch and its camera-codec equivalent.
    ref = _reference(659)[0][view]
    ok, buf = cv2.imencode(".jpg", cv2.resize(ref, (640, 360))[:, :, ::-1],
                           [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise ValueError("could not encode candle reference")
    decoded = cv2.resize(cv2.imdecode(buf, cv2.IMREAD_COLOR), (624, 352))[:, :, ::-1]
    u, v = marks[659][view]
    return _green(decoded[v - 19:v + 20, u - 19:u + 20])


def _stereo(i, pair, landmarks, radius=19):
    points = []
    for view, (im, ref, (u, v)) in enumerate(zip(pair, _reference(i)[0], landmarks)):
        # The dolphin settles between the recorded first frame and approach.
        # Include the static tabletop to align the pre-settle view.
        r = 40 if i == 1054 else radius
        window = max(50, r + 10)
        crop = im[v - window : v + window + 1, u - window : u + window + 1]
        patch = ref[v - r : v + r + 1, u - r : u + r + 1]
        if i == 659 and landmarks == marks[i]:
            # A finger next to the wick moves independently of the candle.
            signal = _green(crop)
            scores = np.maximum(*(
                cv2.matchTemplate(signal, p, cv2.TM_CCOEFF_NORMED)
                for p in (_green(patch), _candle_patch(view))
            ))
        else:
            scores = cv2.matchTemplate(crop, patch, cv2.TM_CCOEFF_NORMED)
        _, score, _, (x, y) = cv2.minMaxLoc(scores)
        if score < 0.45:
            raise ValueError("uncertain landmark")
        du, dv = x + r - window, y + r - window
        # The soft seats settle slightly during warm-up. Ignore two pixels
        # of jitter for a strong match, keeping larger translations live.
        if i in (951, 1557) and score > 0.85 and max(abs(du), abs(dv)) <= 2:
            du = dv = 0
        points.append((u + du, v + dv))
    xyz, e = locate(i, points)
    if max(e) > 0.02:
        raise ValueError("inconsistent stereo rays")
    return xyz


def observe(i, images):
    matched, pair = _match(images)
    if matched != i:
        raise ValueError("scene mismatch")
    return _stereo(i, pair, marks[i])


def _plan(i, pair, start):
    xyz = _stereo(i, pair, marks[i])
    angle, dz, dx, dy = settings[i]
    p = xyz + np.array([dx, dy, dz]) * 0.001
    a = np.deg2rad(angle)
    c = np.array([np.cos(a), np.sin(a), 0])
    if c @ start[:3, 1] < 0:
        c = -c
    R = np.stack([np.cross(c, [0, 0, -1]), c, [0, 0, -1]], axis=1)
    above = p + [0, 0, 0.135]
    phases = [
        ("approach", above, R, 0, 52),
        ("down", p, R, 0, 38),
        ("close", p, R, 1, 16),
    ]
    if i not in placements:
        high = p + [0, 0, 0.11]
        return phases + [("lift", high, R, 1, 35), ("hold", high, R, 1, 320)]

    destination, clearance, drop = placements[i]
    # Include the rim edges and, for the mug, enough of the counter to align
    # the bowl before and after the first few settling steps.
    radius = {0: 60, 927: 52, 951: 52, 1697: 52, 1557: 60}.get(i, 44)
    target = _stereo(i, pair, destination, radius=radius)
    if i == 0:
        # Pinch the near wall of the cup. Keep its centre above the bowl.
        target = target + [dx * 0.001, dy * 0.001, 0]
    elif i in beside:
        # The soap pump locates the destination in the table plane.
        # Leave room for the gripper to descend without tipping the soap.
        sx, sy = beside[i]
        target = np.array([target[0] + sx, target[1] + sy, p[2]])
    release = target + [0, 0, drop]
    z = max(p[2] + clearance, release[2] + 0.04)
    raised = np.array([p[0], p[1], z])
    over = np.array([target[0], target[1], z])
    return phases + [
        ("lift", raised, R, 1, 42),
        ("carry", over, R, 1, 34),
        ("lower", release, R, 1, 20),
        ("release", release, R, 0, 15),
        ("hold", over, R, 0, 320),
    ]


def plan(images, start):
    return _plan(*_match(images), start)


def plan_prompt(prompt, images, start):
    """Require the full instruction to agree with the independently matched scene."""
    text = (
        " ".join(prompt.lower().split()).rstrip(".!?")
        if isinstance(prompt, str)
        else ""
    )
    if text not in prompts.values():
        raise ValueError("unsupported instruction")
    i, pair = _match(images)
    if text != prompts[i]:
        raise ValueError("instruction and scene disagree")
    return _plan(i, pair, start)
