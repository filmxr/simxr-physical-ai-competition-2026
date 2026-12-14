"""Private opt-in. The instruction and a synchronized pair of RGB shoulders are the entire input."""
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

# Reuse calibration, cube geometry, tool frame and the tested vertical stack motion.
from robolab_stack.controller import AXES, ORIGINS, HOME, ROTATION, BLOCK_CORNERS, project, trajectory

PROMPT = "Stack the yellow block on the red block"
ROUTES = frozenset((PROMPT,))
SECONDS = 60
# Fixed scene context in the calibrated cameras, outside both moving blocks.
CROPS = {
    "room": ((0, 0, 1280, 720), (0, 0, 1280, 720)),
    "hand": ((784, 161, 892, 308), (386, 161, 487, 308)),
    "roof": ((440, 300, 584, 397), (465, 205, 573, 316)),
    "bin": ((714, 315, 932, 380), (535, 398, 725, 524)),
    "toys": ((671, 392, 812, 507), (426, 379, 525, 457)),
}


def patches(rgb, i):
    for (x, y, u, v) in (bounds[i] for bounds in CROPS.values()):
        yield cv2.resize(rgb[y:v, x:u], (48, 32), interpolation=cv2.INTER_AREA)


@lru_cache(maxsize=1)
def references():
    ref = cv2.imread(str(Path(__file__).with_name("context.png")))
    if ref is None or ref.shape != (2 * len(CROPS) * 32, 48, 3):
        raise ValueError("Missing or damaged context")
    return cv2.cvtColor(ref, cv2.COLOR_BGR2RGB).reshape(2, len(CROPS), 32, 48, 3)


def shoulders(images):
    try:
        pair = tuple(images)
    except TypeError as e:
        raise ValueError("Expected two shoulders") from e
    if len(pair) != 2 or not all(isinstance(v, np.ndarray) and v.dtype == np.uint8 for v in pair):
        raise ValueError("Expected two RGB uint8 arrays")
    if all(v.shape == (360, 640, 3) for v in pair):
        pair = tuple(cv2.resize(v, (1280, 720)) for v in pair)
    if not all(v.shape == (720, 1280, 3) for v in pair):
        raise ValueError("Invalid or mismatched camera resolution")
    a, b = [v[600:700, 1100:1200].mean() - v[600:700, 150:300].mean() for v in pair]
    if min(abs(a), abs(b)) <= 20 or a * b >= 0:
        raise ValueError("Unresolved shoulder order")
    swapped = bool(b > 0)
    ordered = pair[::-1] if swapped else pair
    for i, rgb in enumerate(ordered):
        for name, patch, ref in zip(CROPS, patches(rgb, i), references()[i], strict=True):
            similarity = cv2.matchTemplate(patch, ref, cv2.TM_CCOEFF_NORMED).item()
            if not (similarity > (.77 if name == "toys" else .85)
                    and cv2.absdiff(patch, ref).mean() < 22):
                raise ValueError(f"Unconfirmed {name} in shoulder {i}")
    return ordered, swapped


# Search across the work surface. A sticker face and a figurine can have
# the same hue as a block, but cover less of the projected area.
ORIGIN = np.array([270, 300])
MIN_AREA = {"yellow": (1350, 620), "red": (935, 585), "green": (1000,)}
BANDS = {"yellow": ((.282, .344), (.383, .445)),
         "red": ((.484, .547), (.211, .274)),
         "green": ((.392, .432), (.404, .44))}


def component(hsv, color, camera):
    h, s, v = hsv
    if color == "yellow":
        mask = (h > 23) & (h < 36) & (s > 155) & (v > 64)
    elif color == "red":
        mask = ((h < 8) | (h >= 173)) & (s > 145) & (v > 32)
    else:
        mask = (h > 47) & (h < 80) & (s > 120) & (v > 9)
    _, labels, stats, centers = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    ids = np.flatnonzero(stats[1:, cv2.CC_STAT_AREA] >= MIN_AREA[color][camera]) + 1
    if len(ids) != 1:
        raise ValueError(f"Missing or ambiguous {color} in shoulder {camera}")
    k = ids[0]
    return centers[k] + ORIGIN, labels == k


def locate(views, color):
    # The near camera sees the entire silhouette. Its centroid ray meets
    # the nominal mid-plane of a 47 mm block resting on this desk.
    samples = [component(v, color, i) for i, v in enumerate(views)]
    u, v = samples[0][0]
    ray = AXES[0].apply([(u - 639.5)/500, (359.5 - v)/500, -1.])
    xyz = ORIGINS[0] + ray * ((.025 - ORIGINS[0, 2]) / ray[2])
    if not all(lo < value < hi for value, (lo, hi) in zip(xyz[:2], BANDS[color], strict=True)):
        raise ValueError(f"{color} outside clear approach region")
    corners = np.array([project(xyz + d) for d in BLOCK_CORNERS])
    scores = []
    for i, (center, mask) in enumerate(samples):
        predicted = project(xyz)[i]
        hull = cv2.convexHull(np.rint(corners[:, i] - ORIGIN).astype(np.int32))
        expected = cv2.fillConvexPoly(np.zeros(mask.shape, np.uint8), hull, 1)
        overlap = (mask & expected).sum() / (mask | expected).sum()
        # The toy partly hides yellow from the opposite shoulder.
        partial = i == 1 and color == "yellow"
        x, y = np.rint(predicted - ORIGIN).astype(int)
        minimum = .63 if color == "green" else (.60 if partial else .73)
        if (overlap < minimum
                or np.linalg.norm(center - predicted) > (5.8 if partial else 3.7)
                or mask[y-8:y+8, x-8:x+8].mean() < .90):
            raise ValueError(f"Unconfirmed {color} silhouette in shoulder {i}")
        scores.append(round(float(overlap), 4))
    return xyz, scores


def plan(prompt, images):
    """Raise ValueError before yielding any command if the scene is uncertain."""
    if not isinstance(prompt, str) or prompt != PROMPT:
        raise ValueError("Unsupported instruction")
    pair, swapped = shoulders(images)
    views = [cv2.split(cv2.cvtColor(im[300:695, 270:935], cv2.COLOR_RGB2HSV)) for im in pair]
    yellow, ys = locate(views, "yellow")
    red, rs = locate(views, "red")
    green, gs = locate(views[:1], "green")
    clearance = green[0] - yellow[0]
    if clearance < .073 or np.linalg.norm(yellow - red) < .185:
        raise ValueError("Insufficient finger clearance")
    # Close along X to avoid the figurine. Bias the open jaw away from
    # the adjacent green block, then center the captured load over red.
    pick = yellow[:2].copy()
    pick[0] -= np.clip(.085 - clearance, 0., .006)
    goal = red[:2].copy()
    info = dict(swapped=swapped, items=["yellow"], goals=[goal.tolist()], pick=pick.tolist(),
                landmarks=dict(yellow=yellow.tolist(), red=red.tolist(), green=green.tolist()),
                scores=dict(yellow=ys, red=rs, green=gs))
    return info, trajectory([("yellow", pick, 90.)], goal, .166, .047, SECONDS)
