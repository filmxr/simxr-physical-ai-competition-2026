"""Stereo fits from the ordered Molmo shoulder images, in lab calibration coordinates."""
import cv2
import numpy as np
from scipy.optimize import least_squares

from lab_skills import project

TABLE = .750
UP = np.array([0., 0., 1.])
norm = np.linalg.norm


def component(rgb, color):
    h, s, v = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
    if color == "plate":
        mask = ((h < 8) | (h > 165)) & (s > 112) & (v > 38)
        low, high = 440, 13000
    elif color == "cup":
        mask = (h <= 25) & (s > 100) & (v > 40)
        low, high = 170, 3900
    else:
        mask = (h >= 94) & (h <= 136) & (s >= 55) & (v > 32)
        low, high = (210, 6000) if color == "book" else (15, 320)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    candidates = []
    for i in range(1, n):
        x, y, w, height, area = stats[i]
        if x < 90 or x+w > 534 or not low <= area <= high:
            continue
        if color == "cap" and (w > 32 or height > 26 or not .55 < w/height < 3.2):
            continue
        if color == "book" and (w < 40 or w < 1.4*height):
            continue
        if color == "cup" and not .46 < w/height < 1.5:
            continue
        candidates.append(i)
    if len(candidates) != 1:
        raise ValueError(f"{color} segmentation ambiguous")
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


def center_of(views, color, lo, hi):
    pixels = [component(rgb, color).mean(0) for rgb, _ in views]
    point = triangulate(views, pixels, .027 if color == "book" else .016)
    if not lo < point[2]-TABLE < hi:
        raise ValueError(f"unexpected {color} height")
    return point


def pen_grasp(views):
    # The orange cup silhouette includes the wall. Estimate its centre first,
    # then triangulate the exposed dark end above its rim independently.
    cups = [component(rgb, "cup") for rgb, _ in views]
    cup = triangulate(views, [p.mean(0) for p in cups])
    if not .019 < cup[2]-TABLE < .066:
        raise ValueError("cup not supported")
    tips = []
    for (rgb, _), pixels in zip(views, cups):
        u, v = pixels.mean(0)
        width = np.ptp(pixels[:, 0])+1
        top = pixels[:, 1].min()
        yy, xx = np.indices(rgb.shape[:2])
        dark = (rgb.max(axis=2) < 70) & (np.ptp(rgb, axis=2) < 34)
        roi = dark & (np.abs(xx-u) < 1.2*width) & (yy >= top-1.15*width) & (yy < top+.23*width)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(roi.astype(np.uint8))
        choices = []
        for i in range(1, n):
            x, y, w, h, area = stats[i]
            if area < 5 or area > .22*width**2 or y > top-3 or y+h < top-.42*width:
                continue
            rows, cols = np.where(labels == i)
            head = rows <= y+2
            choices.append(np.array([cols[head].mean(), rows[head].mean()]))
        if len(choices) != 1:
            raise ValueError("pen tip unresolved")
        tips.append(choices[0])
    tip = triangulate(views, tips, .022)
    axis = tip[:2]-cup[:2]
    reach = norm(axis)
    if not .024 < reach < .10 or not .092 < tip[2]-TABLE < .157:
        raise ValueError("invalid pen lean")
    axis /= reach
    # The fingers deepen ~14 mm as they close. Centre their pads just below
    # the visible endpoint and keep the open hand above the cup.
    return np.r_[tip[:2]-.010*axis, max(TABLE+.111, tip[2]-.003)], axis


def plate_fit(views):
    # Fit the projected support of the raised rim, accounting for perspective.
    angles = np.arange(96)*2*np.pi/96
    ring = np.c_[np.cos(angles), np.sin(angles), np.zeros_like(angles)]
    directions = ring[::4, :2].T
    masks = [component(rgb, "plate") for rgb, _ in views]
    seed = triangulate(views, [p.mean(0) for p in masks], .04)
    outlines = [(p @ directions).max(0)+.5 for p in masks]

    def error(params):
        x, y, radius, height = params
        rim = [x, y, TABLE+height] + radius*ring
        foot = [x, y, TABLE] + .63*radius*ring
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
    return np.array([x, y, TABLE+height]), radius


def camera_pair_from_operator(op):
    from lab_start_geometry import recorded_room
    match = recorded_room(op.shoulder_images)
    if not match or match[0] != "molmo":
        raise ValueError("unrecognized room")
    pair = op.shoulder_images[::-1] if match[1] else op.shoulder_images
    return list(zip(pair, op.calibration.values(), strict=True))
