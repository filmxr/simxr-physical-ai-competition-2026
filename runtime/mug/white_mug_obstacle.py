"""Stereo white mug candidates in robot-root metres. No state or actions.

Visible white centroids approximate body centers. Confidence is a heuristic
for geometric agreement. Rejection or an omitted object never implies free
space. Requires synchronized supplier RGB and a same-frame red rim fit.
"""

import cv2
import numpy as np

from .wrist_rim_observer import _SHOULDERS, _project


def _reject(reason):
    return {"reason": reason, "confidence": 0.0, "obstacles": []}


def _components(rgb, cam, body):
    _, axes, f = cam
    # Search around the red body with padding for complete silhouettes.
    x, y = np.rint(_project(body, cam)).astype(int)
    x0, y0 = max(0, x - 225), max(0, y - 225)
    crop = rgb[y0:y + 226, x0:x + 226]
    r, g, b = cv2.split(crop)
    lo = cv2.min(cv2.min(r, g), b)
    hi = cv2.max(cv2.max(r, g), b)
    mask = ((lo >= 137) & (hi - lo < 48)).astype(np.uint8)
    _, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
    for label, (i, j, w, h, area) in enumerate(stats[1:], 1):
        if i == 0 or j == 0 or i + w >= mask.shape[1] or j + h >= mask.shape[0]:
            continue
        # Reject fragments and elongated utensils before stereo matching.
        if area < 650 or area < .48 * w * h or max(w, h) > 1.55 * min(w, h):
            continue
        # Blue print can survive the low-chroma mask under warm lighting.
        box = np.s_[j:j + h, i:i + w]
        blue = cv2.subtract(b[box], r[box]) > 12
        if np.count_nonzero(blue & (labels[box] == label)) > .10 * area:
            continue
        u, v = centers[label] + (x0, y0)
        ray = axes @ [(u - 639.5) / f, (359.5 - v) / f, -1.]
        yield ray, np.array([w, h, np.sqrt(area)]) / f


def _nearby(shoulders, body, confidence):
    left, right = [list(_components(im, cam, body))
                   for im, cam in zip(shoulders, _SHOULDERS)]
    a, b = (cam[0] for cam in _SHOULDERS)
    matches = []
    for i, (u, size_l) in enumerate(left):
        for j, (v, size_r) in enumerate(right):
            ldepth, rdepth = np.linalg.lstsq(
                np.column_stack((u, -v)), b - a, rcond=None)[0]
            if min(ldepth, rdepth) <= 0:
                continue
            p, q = a + ldepth * u, b + rdepth * v
            center = (p + q) / 2
            gap = np.linalg.norm(p - q)
            distance = np.linalg.norm((center - body)[:2])
            if gap > .014 or not .065 <= center[2] <= .135 or not .06 <= distance <= .24:
                continue
            # Apparent metric spans and square roots of projected areas.
            sizes = np.array([ldepth * size_l, rdepth * size_r])
            spans, widths = sizes[:, :2], sizes[:, 2]
            ratio = widths.min() / widths.max()
            if spans.min() < .065 or spans.max() > .15 or ratio < .70:
                continue
            if widths.min() < .060 or widths.max() > .115:
                continue
            matches.append((i, j, {
                "center": center, "distance_xy": float(distance),
                "ray_gap": float(gap),
                "confidence": float(min(confidence, ratio * (1 - gap / .022))),
            }))
    if not matches:
        return _reject("no supported nearby stereo pair")
    if any(len({pair[k] for pair in matches}) != len(matches) for k in (0, 1)):
        return _reject("ambiguous stereo correspondence")
    obstacles = sorted((m[2] for m in matches), key=lambda m: m["distance_xy"])
    return {"reason": None, "confidence": obstacles[0]["confidence"],
            "red_body": body, "obstacles": obstacles}


def observe(shoulders, rim):
    """Pass (left, right) and wrist_rim_observer.observe output.

    Obstacles are nearest first by planar center distance, up to 24 cm.
    Top-level confidence describes the nearest. Check reason before use.
    """
    if not isinstance(shoulders, (tuple, list)) or len(shoulders) != 2 or any(
        not isinstance(im, np.ndarray) or im.shape != (720, 1280, 3)
        or im.dtype != np.uint8 for im in shoulders
    ):
        return _reject("need ordered 720x1280 uint8 RGB shoulders")
    if not isinstance(rim, dict) or rim.get("reason"):
        return _reject("missing or rejected red rim")
    try:
        c, axis = (np.asarray(rim[k], dtype=float) for k in ("center", "axis"))
        score = float(rim["confidence"])
    except (KeyError, TypeError, ValueError):
        return _reject("incomplete red rim")
    if (c.shape != (3,) or axis.shape != (3,) or not .5 <= score <= 1
            or not .98 <= np.linalg.norm(axis) <= 1.02 or axis[2] < .5
            or not (.25 <= c[0] <= .71 and abs(c[1]) <= .32 and .08 <= c[2] <= .20)):
        return _reject("uncertain or unsupported red rim")
    # Halfway down the approximately 80 mm shell, ignoring the handle.
    return _nearby(shoulders, c - .040 * axis, score)


def approach(body_centers, white_center, tolerance=.005):
    """Maximum XY approach from start along a polyline, fixed white center.

    Accept XY or XYZ metres. Includes between-sample minima and transient
    approaches even if the path retreats. Does not estimate contact.
    """
    path, target = (np.asarray(x, dtype=float) for x in (body_centers, white_center))
    if (path.ndim != 2 or len(path) < 2 or path.shape[1] not in (2, 3)
            or target.shape not in ((2,), (3,)) or not np.isfinite(path).all()
            or not np.isfinite(target).all() or not 0 <= tolerance < np.inf):
        raise ValueError("need finite centers, at least two samples and nonnegative tolerance")
    offsets = path[:, :2] - target[:2]
    steps = np.diff(offsets, axis=0)
    squared = (steps * steps).sum(axis=1)
    t = -(offsets[:-1] * steps).sum(axis=1) / np.maximum(squared, 1e-20)
    closest = offsets[:-1] + t.clip(0, 1)[:, None] * steps
    minimum = float(np.linalg.norm(closest, axis=1).min())
    start = float(np.linalg.norm(offsets[0]))
    return {"toward": start - minimum > tolerance, "start_xy": start,
            "minimum_xy": minimum, "decrease_xy": start - minimum}
