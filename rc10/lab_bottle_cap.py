"""Find a single dark blue cap supported by an upright bottle in both shoulders."""
from itertools import product

import cv2
import numpy as np

from lab_molmo_vision import TABLE, norm, triangulate
from lab_skills import project


def _proposals(rgb):
    # Keep the existing blue and size gates. Exclude the much lighter glass
    # before labeling, so a blue fringe on the neck cannot join it to the cap.
    h, s, v = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
    blue = (h >= 94) & (h <= 136) & (s >= 55) & (v > 32)
    dark = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) < 108
    _, _, stats, centers = cv2.connectedComponentsWithStats((blue & dark).astype(np.uint8))
    candidates = []
    for (x, y, w, height, area), pixel in zip(stats[1:], centers[1:]):
        if (x >= 90 and x+w <= 534 and 15 <= area <= 320 and
                w <= 32 and height <= 26 and .55 < w/height < 3.2 and
                area >= .48*w*height):
            candidates.append((pixel, w, height))
    if not 1 <= len(candidates) <= 8:
        raise ValueError("unresolved bottle cap")
    return candidates


def _scale(point, rgb, cam):
    # Horizontal tangent to an upright cylinder, in the camera's image plane.
    eye = np.asarray(cam["camera_to_world"])[:2, 3]
    dx, dy = point[:2] - eye
    across = np.array([-dy, dx, 0.]) / np.hypot(dx, dy)
    ends = project(point + np.array([-.016, .016])[:, None]*across, rgb, cam)
    return norm(ends[1]-ends[0])


def _supported(point, rgb, cam):
    # Test the silhouette of the 88 mm body below the neck. Shading can make
    # one side disappear against the wall, so require evidence down the body
    # and on both sides, without demanding both edges on every scanline.
    z = TABLE + np.linspace(.028, .21, 10)
    axis = np.column_stack((np.tile(point[:2], (len(z), 1)), z))
    centers = project(axis, rgb, cam)
    radius = _scale(point, rgb, cam) * (.044/.032)
    offsets = np.array([-1.28, -.72, 0., .72, 1.28])
    x = np.rint(centers[:, :1] + radius*offsets).astype(int)
    y = np.rint(centers[:, 1:]).astype(int)
    if x.min() < 0 or x.max() >= rgb.shape[1] or y.min() < 0 or y.max() >= rgb.shape[0]:
        return False
    pixels = rgb[y, x].astype(float)
    gray = pixels.mean(axis=2)
    edges = np.abs(gray[:, [0, 4]] - gray[:, [1, 3]]) >= 21
    body = pixels[:, 2]
    neutral = (np.ptp(body, axis=1) < 45) & (body.mean(1) > 65) & (body.mean(1) < 220)
    return (neutral.sum() >= 8 and edges.any(axis=1).sum() >= 7 and
            edges.sum(axis=0).min() >= 2 and edges[:4].all(axis=1).any())


def bottle_cap(views):
    matches = []
    for pair in product(*(_proposals(rgb) for rgb, _ in views)):
        try:
            point = triangulate(views, [p[0] for p in pair], tolerance=.008)
        except ValueError:
            continue
        if not .288 < point[2] - TABLE < .326:
            continue
        for (rgb, cam), (pixel, width, height) in zip(views, pair, strict=True):
            diameter = _scale(point, rgb, cam)
            if (norm(project(point[None], rgb, cam)[0] - pixel) > 2.2 or
                    not .70 < width/diameter < 1.36 or not .42 < height/diameter < 1.05):
                break
        else:
            matches.append(point)
    # Never choose between two plausible stereo solutions by size or score.
    if len(matches) != 1 or not all(_supported(matches[0], *view) for view in views):
        raise ValueError("bottle stereo or silhouette ambiguous")
    return matches[0]
