"""Private standard measuring cup planner. RGB shoulders in either order, 15 Hz eef_frame."""
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

PROMPT = "Pick up the orange measuring cup"
ROUTES = frozenset([PROMPT])
HOME = np.array([.3597, 0., .47177])
ROTATION = np.array([[0., -1., 0.], [-1., 0., 0.], [0., 0., -1.]])
# Shoulder calibration and mount check from the standard tabletop controllers.
AXES = Rotation.from_quat([[-.195, .399, .805, -.393], [.399, -.195, -.393, .805]])
ORIGINS = np.array([[.05, .57, .66], [.05, -.57, .66]])
# Annotations of the rim center in the two reference photographs, in pixels.
RIM = np.array([[879, 357], [633, 512]])
CROPS = ((846, 341), (538, 481))
HERE = Path(__file__).parent


@lru_cache(maxsize=8)
def reference(name, i):
    im = cv2.imread(str(HERE / f"{name}{i}.png"))
    if im is None:
        raise ValueError("Missing visual reference")
    return im


def shoulders(images):
    try:
        pair = tuple(np.asarray(v) for v in images)
    except TypeError as exc:
        raise ValueError("Missing shoulders") from exc
    if len(pair) != 2 or any(im.dtype != np.uint8 for im in pair) or pair[0].shape != pair[1].shape:
        raise ValueError("Expected matched RGB uint8 shoulders")
    if pair[0].shape == (360, 640, 3):
        pair = tuple(cv2.resize(im, (1280, 720)) for im in pair)
    if pair[0].shape != (720, 1280, 3):
        raise ValueError("Uncalibrated shoulder resolution")
    a, b = [v[600:700, 1100:1200].mean() - v[600:700, 150:300].mean() for v in pair]
    if b > 20 and a < -20:
        return pair[::-1], True
    if a > 20 and b < -20:
        return pair, False
    raise ValueError("Indeterminate shoulder order")


def locate(rgb, i):
    im = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    room = cv2.resize(im[20:182, 130:1150], (64, 12), interpolation=cv2.INTER_AREA)
    u, v = ((851, 198), (420, 201))[i]
    mount = im[v-45:v+45, u-36:u+36]
    x, y, w, h = ((580, 250, 205, 192), (360, 270, 169, 170))[i]
    context = cv2.resize(im[y:y+h, x:x+w], (48, 44), interpolation=cv2.INTER_AREA)
    if (cv2.absdiff(room, reference("room", i)).mean() > 5.5 or
            cv2.matchTemplate(mount, reference("mount", i), cv2.TM_CCOEFF_NORMED)[0, 0] < .89 or
            cv2.absdiff(context, reference("kitchen", i)).mean() > 23):
        raise ValueError("Unknown room, arm pose or cooking scene")

    ref = reference("cup", i)
    h, w = ref.shape[:2]
    x, y = CROPS[i]
    span = 36
    roi = im[y-span:y+h+span, x-span:x+w+span]
    corr = cv2.matchTemplate(roi, ref, cv2.TM_CCOEFF_NORMED)
    _, score, _, (a, b) = cv2.minMaxLoc(corr)
    cv2.circle(corr, (a, b), 16, -1, -1)
    patch = roi[b:b+h, a:a+w]
    if score < .76 or score - corr.max() < .12 or cv2.absdiff(patch, ref).mean() > 26:
        raise ValueError("Weak or ambiguous cup match")

    # Require the orange body and the narrow handle extending from it.
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (5, 86, 125), (34, 255, 255))
    body, handle = ((mask[8:31, 15:46], mask[34:52, 33:39]) if i == 0 else
                    (mask[16:55, 72:115], mask[24:31, 15:57]))
    if body.mean() < .85 * 255 or handle.mean() < .67 * 255:
        raise ValueError("Cup or handle obscured")

    u, v = RIM[i] + [a-span, b-span]
    # The spoon must remain on the far side of the pinch in both views.
    plate = cv2.cvtColor(im[v-45:v+95, u-40:u+98], cv2.COLOR_BGR2HSV)
    blue = np.argwhere(cv2.inRange(plate, (80, 80, 74), (114, 255, 255)))
    low, high, center = ((55, 510, [1, 21]), (750, 1850, [38, 38]))[i]
    if not low <= len(blue) <= high or np.linalg.norm(blue.mean(0) - [45, 40] - center) > 13:
        raise ValueError("Unexpected neighboring utensil")
    return [int(u), int(v)], round(score, 4)


def project(xyz):
    rays = AXES.inv().apply(xyz - ORIGINS)
    return rays[:, :2] * [-500, 500] / rays[:, 2:] + [639.5, 359.5]


def triangulate(pixels):
    fit = least_squares(lambda xyz: (project(xyz) - pixels).ravel(), [.4, -.3, .06])
    if not fit.success or np.linalg.norm(fit.fun) > 3 or not .050 < fit.x[2] < .070:
        raise ValueError("Shoulders disagree on rim geometry")
    return fit.x


def plan(prompt, images):
    """Check everything eagerly. ValueError tells the caller to defer before motion."""
    if not isinstance(prompt, str) or prompt != PROMPT:
        raise ValueError("Unsupported instruction")
    pair, swapped = shoulders(images)
    pixels, scores = zip(*(locate(im, i) for i, im in enumerate(pair)))
    rim = triangulate(pixels)
    origin = triangulate(RIM)[:2]
    offset = rim[:2] - origin
    if np.linalg.norm(offset) > .042:
        raise ValueError("Cup outside the clear approach region")
    # Suppress sub-pixel variation between raw and JPEG-decoded observations.
    center = origin + .006 * np.rint(offset / .006)
    return dict(swapped=swapped, seconds=60, pixels=list(pixels), scores=list(scores),
                rim=rim.tolist(), center=center.tolist()), trajectory(center)


def trajectory(center):
    # Pinch the exposed wall between the handle and spoon. The inner pad
    # enters the opening and the outer pad descends clear of the handle.
    yaw = np.deg2rad(-35)
    xy = center + .042 * np.array([-np.sin(yaw), np.cos(yaw)])
    previous = np.r_[HOME, 0.]
    phases = [
        ("align", .388, 0, 42),
        ("descend", .179, 0, 33),
        ("seat", .179, 0, 5),
        ("close", .179, 1, 11),
        ("lift", .355, 1, 32),
    ]
    for phase, z, grip, ticks in phases:
        end = np.r_[xy, z, yaw]
        for t in np.arange(1, ticks+1) / ticks:
            pose = previous + (end-previous) * (t*t*(3-2*t))
            rotation = Rotation.from_euler("z", pose[3]).as_matrix() @ ROTATION
            yield phase, pose[:3], rotation, grip
        previous = end
    for _ in range(60*15 - sum(p[-1] for p in phases)):
        yield "hold", end[:3].copy(), rotation.copy(), 1
