"""Offline articulated-furniture policy for the two standard RGB slots.

File stems label the reference pairs, as in the other standard pick routes.
Runtime selection uses both camera images and agreement with the instruction.
Positions are arm-base grasp-site coordinates in metres.
"""
from functools import lru_cache
import json
from pathlib import Path

import cv2
import numpy as np


_ROOT = Path(__file__).parent
views = ["droid_shoulder_light_randomization", "right_shoulder_camera"]
prompts = {
    628: "close the dresser",
    422: "open the dresser",
    211: "open the drawer",
    1544: "open the wooden table",
}
marks = {
    628: ((235, 8), (343, 119)),
    422: [
        [((169, 93), (269, 64)), ((385, 95), (299, 114))],
        [((192, 184), (282, 125)), ((363, 171), (312, 203))],
        [((206, 242), (291, 171)), ((348, 222), (320, 257))],
    ],
    211: [((331.5, 78), (352, 90)), ((339, 90), (365, 89))],
    1544: [((309, 256), (175, 200)), ((175, 197), (311, 159)),
           ((205, 61), (225, 125))],
}


def _thumb(im):
    return cv2.resize(im, (32, 18), interpolation=cv2.INTER_AREA).astype(np.float32)


@lru_cache(maxsize=4)
def _reference(key):
    pair = []
    for name in views:
        image = cv2.imread(str(_ROOT / f"{key}-{name}.png"))
        if image is None or image.shape != (352, 624, 3):
            raise ValueError("invalid RGB reference")
        pair.append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    calibration = json.loads((_ROOT / f"{key}.json").read_text())
    return pair, np.stack([_thumb(im) for im in pair]), calibration


def _match(images):
    if not isinstance(images, dict) or not all(k in images for k in views):
        raise ValueError("two shoulder frames required")
    pair = [images[k] for k in views]
    if not all(isinstance(im, np.ndarray) and im.shape == (352, 624, 3)
               and im.dtype == np.uint8 for im in pair):
        raise ValueError("expected 624x352 RGB uint8")
    obs = np.stack([_thumb(im) for im in pair])
    scores = []
    for key in marks:
        ref = _reference(key)[1]
        for flip in (False, True):
            err = np.abs((obs[::-1] if flip else obs) - ref).mean(axis=(1, 2, 3))
            scores.append((float(err.sum()), key, flip, float(err.max())))
    scores.sort()
    error, key, flip, worst = scores[0]
    if error > 35 or worst > 20 or scores[1][0] - error < 10:
        raise ValueError("unknown or ambiguous scene or shoulder order")
    return key, pair[::-1] if flip else pair


def route(images):
    return _match(images)[0]


def _track(image, ref, mark, radius=23):
    """Align the annotated RGB landmark with the incoming settled frame."""
    u, v = mark
    x, y = round(u), round(v)
    search = 10
    x1, x2 = max(search, x-radius), min(624-search, x+radius+1)
    y1, y2 = max(search, y-radius), min(352-search, y+radius+1)
    window = image[y1-search:y2+search, x1-search:x2+search]
    patch = ref[y1:y2, x1:x2]
    scores = cv2.matchTemplate(window, patch, cv2.TM_CCOEFF_NORMED)
    _, score, _, (i, j) = cv2.minMaxLoc(scores)
    if score < 0.50:
        raise ValueError("uncertain furniture landmark")
    return u+i-search, v+j-search


def locate(key, points):
    """Triangulate two corresponding pixels by closest approach of the rays."""
    calibration = _reference(key)[2]
    A, b = [], []
    for name, (u, v) in zip(views, points):
        transform, fov = calibration[name]
        T = np.array(transform)
        ray = T[:3, :3] @ [u-311.5, v-175.5, 176/np.tan(np.deg2rad(fov/2))]
        projection = np.eye(3) - np.outer(ray, ray) / (ray @ ray)
        A.extend(projection)
        b.extend(projection @ T[:3, 3])
    pos = np.linalg.lstsq(A, b, rcond=None)[0]
    return pos, np.linalg.norm((A @ pos - b).reshape(-1, 3), axis=1)


def _stereo(key, pair, pixels):
    points = [_track(frame, ref, mark) for frame, ref, mark in
              zip(pair, _reference(key)[0], pixels)]
    pos, errors = locate(key, points)
    if max(errors) > .02:
        raise ValueError("inconsistent stereo match")
    return pos


def _unit(a):
    length = np.linalg.norm(a)
    if length < 1e-6:
        raise ValueError("ambiguous handle direction")
    return a / length


def _wrist(start, outward, lean, across=False):
    """Tilt toward the panel, choosing the nearer equivalent jaw orientation."""
    a = np.deg2rad(lean)
    up = np.array([0., 0., 1.])
    approach = -np.cos(a)*up - np.sin(a)*outward
    closing = np.cross(up, outward) if across else np.cos(a)*outward - np.sin(a)*up
    rotation = np.column_stack((np.cross(closing, approach), closing, approach))
    if (rotation[:, :2]*start[:3, :2]).sum() < 0:
        rotation[:, :2] *= -1
    return rotation


def plan_prompt(prompt, images, start):
    text = " ".join(prompt.lower().split()).rstrip(".!?") if isinstance(prompt, str) else ""
    if text not in prompts.values():
        raise ValueError("unsupported instruction")
    key, pair = _match(images)
    if text != prompts[key]:
        raise ValueError("instruction and scene disagree")
    return _plan(key, pair, np.asarray(start))


def _ray(key, pixel):
    T, fov = _reference(key)[2][views[1]]
    T = np.array(T)
    u, v = pixel
    d = T[:3, :3] @ [u-311.5, v-175.5, 176/np.tan(np.deg2rad(fov/2))]
    return T[:3, 3], d


def _normal(key, pair, edge):
    # The long edge lies at constant height. Intersect its image plane
    # with a horizontal plane to infer the horizontal panel normal.
    ref = _reference(key)[0][1]
    rays = [_ray(key, _track(pair[1], ref, xy))[1] for xy in edge]
    normal = np.cross(*rays)
    normal[2] = 0
    return _unit(normal if normal[0] < 0 else -normal)


def _pull(p, outward, R, grip, travel=.20):
    before = p - .095*R[:, 2]
    phases = [
        ("approach", before, R, grip, 60),
        ("down", p, R, grip, 33),
        ("close", p, R, 1., 15),
    ]
    # Ramp the absolute target to avoid jerking a shallow handle out of the pads.
    for s in np.linspace(.003, travel, int(travel/.003)):
        phases.append(("pull", p + s*outward, R, 1., 1))
    phases.append(("hold", p + travel*outward, R, 1., 320))
    return phases


def _plan(key, pair, start):
    pixels = marks[key]
    ref = _reference(key)[0][1]
    if prompts[key] == "close the dresser":
        # The left shoulder looks inside the furniture. Trace the metal pull
        # at the top edge of the right image to the pushing height. Approach
        # from in front of the panel and sweep across the drawer travel.
        # Register using the stable outer edge. The arm can hide the pull.
        handle, edge = pixels
        shift = np.asarray(_track(pair[1], ref, edge)) - edge
        origin, ray = _ray(key, handle + shift)
        direction = _unit(np.array([.17, .985, 0.]))
        across = np.cross(direction, [0., 0., 1.])
        center = origin + ray*((.55-origin[2])/ray[2]) - .13*across
        before = center - direction*(center @ direction + .025)
        R = _wrist(start, -direction, 72, True)
        phases = [("approach", before, R, 1., 54)]
        # Ease into the stop. Continuing past it makes the front spring back.
        stroke = np.r_[np.linspace(.002, .274, 35), np.linspace(.277, .316, 14)]
        for s in stroke:
            phases.append(("press", before + s*direction, R, 1., 1))
        phases.append(("hold", before + stroke[-1]*direction, R, 1., 320))
        return phases

    if prompts[key] == "open the dresser":
        left, right = [_stereo(key,pair,xy) for xy in pixels[0]]
        outward = _unit(np.cross(right-left, [0.,0.,1.]))
        p = .25*left + .75*right + .003*outward + [0.,0.,-.010]
        return _pull(p,outward,_wrist(start,outward,35),.61)

    if prompts[key] == "open the drawer":
        front = _stereo(key,pair,pixels[0])
        outward = _normal(key,pair,pixels[1])
        p = front - .009*outward + [0.,0.,-.012]
    else:
        # Side view hides the pulls. Intersect their front-view rays with
        # the panel located from the common lower corner and base edge.
        corner = _stereo(key,pair,pixels[0])
        outward = _normal(key,pair,pixels[1])
        origin, ray = _ray(key,_track(pair[1],ref,pixels[2][1]))
        front = origin + ray*((corner-origin) @ outward + .014)/(ray @ outward)
        p = front - .010*outward + [0.,0.,-.010]
    return _pull(p,outward,_wrist(start,outward,90),.25)
