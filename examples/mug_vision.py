"""Red mug base detection extracted from the Sim XR RC10 mug router."""

import cv2
import numpy as np


def red_mask(h, s, v):
    return (((h <= 4) | (h >= 171)) & (s > 95) & (v > 45)).astype(np.uint8)


def foot_marker(rgb, wrist=False, near=None):
    """Find a single light disc surrounded by the inverted red foot."""
    h, s, v = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
    red = red_mask(h, s, v)
    bright = ((s < 115) & (v > 130)).astype(np.uint8)
    _, _, stats, centers = cv2.connectedComponentsWithStats(bright)
    lo, hi, radius = (170, 950, 32) if wrist else (10, 105, 11)
    hits = []
    for (x, y, w, height, area), uv in zip(stats[1:], centers[1:]):
        if not (lo <= area <= hi and .65 < w / height < 2.8):
            continue
        if near is not None and np.linalg.norm(uv - near) > 62:
            continue
        u, v = np.rint(uv).astype(int)
        patch = red[v-radius:v+radius+1, u-radius:u+radius+1]
        if patch.shape == (2*radius+1,)*2 and patch.mean() > .64:
            hits.append(uv)
    if len(hits) != 1:
        raise ValueError("Missing or ambiguous inverted red mug")
    return hits[0], red


if __name__ == "__main__":
    from pathlib import Path

    path = Path(__file__).with_name("wrist.png")
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(path)
    center, _ = foot_marker(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), wrist=True)
    print(f"Base marker in wrist image (pixels): x={center[0]:.2f}, y={center[1]:.2f}")
