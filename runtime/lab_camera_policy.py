"""Small stereo color localizer. Inputs are RGB, fixed camera calibration and a tabletop prior."""
from itertools import product

import cv2
import numpy as np


COLOR_RANGES = {
    "orange": ((4, 25), 110, 75),
    "green": ((35, 91), 100, 45),
    "yellow": ((18, 38), 110, 85),
    "blue": ((90, 139), 100, 65),
    "red": ((168, 9), 100, 55),
    "purple": ((125, 169), 80, 46),
}


def image_candidates(rgb, color, regions=None):
    hue, sat, value = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
    (low, high), min_sat, min_value = COLOR_RANGES[color]
    color_hue = ((hue >= low) & (hue <= high)) if low <= high else ((hue >= low) | (hue <= high))
    mask = (color_hue & (sat >= min_sat) & (value >= min_value)).astype("uint8")
    n, _, stats, centres = cv2.connectedComponentsWithStats(mask, connectivity=8)
    candidates = [(centres[i], int(stats[i, cv2.CC_STAT_AREA])) for i in range(1, n)
                  if 12 <= stats[i, cv2.CC_STAT_AREA] <= rgb.shape[0] * rgb.shape[1] * .06]
    if regions is not None:
        candidates = [
            (centre, area) for centre, area in candidates
            if any(box["xmin"]-9 <= centre[0] <= box["xmax"]+9 and
                   box["ymin"]-9 <= centre[1] <= box["ymax"]+9 for box in regions)
        ]
    return sorted(candidates, key=lambda x: -x[1])[:9]


def rays(rgb, calibration, color, regions=None):
    height, width = rgb.shape[:2]
    focal = height / (2 * np.tan(np.deg2rad(calibration["vertical_fov_deg"])/2))
    basis = np.asarray(calibration["camera_to_world"], dtype=float)
    for ((x,y), area) in image_candidates(rgb, color, regions):
        v = basis[:3,:3] @ [(x-(width-1)/2)/focal, (y-(height-1)/2)/focal, 1.]
        yield basis[:3,3], v/np.linalg.norm(v), area


def stereo_point(frames, calibrations, color, *, z_min, z_max, near=None, regions=None):
    if len(calibrations) != 2:
        raise ValueError("This estimator requires two independently calibrated cameras")
    candidates = []
    for (a, u, aa), (b, v, bb) in product(*(rays(frames[k], c, color, None if regions is None else regions[k]) for k,c in calibrations.items())):
        dist = np.linalg.lstsq(np.stack([u,-v],axis=1), b-a, rcond=None)[0]
        if min(dist) <= 0.:
            continue
        pa, pb = a+dist[0]*u, b+dist[1]*v
        p = .5*(pa+pb)
        error = float(np.linalg.norm(pa-pb))
        if error>.036 or not (.25<p[0]<.95 and -.42<p[1]<.42 and z_min<p[2]<z_max):
            continue
        prior = 0. if near is None else float(np.linalg.norm(p-near))
        score = error + .35*prior - .003*np.log(float(min(aa,bb)))
        candidates.append((score,p,error))
    if not candidates:
        return None
    _, p, error = min(candidates,key=lambda x:x[0])
    return {"xyz":p, "stereo_gap_m":error}


def shoulder_order(frames, calibrations, colors):
    """Infer shoulder ordering by agreement of plausible tabletop RGB rays."""
    views = list(calibrations)
    orders = (tuple(views), tuple(reversed(views)))
    candidates = []
    for order in orders:
        mapped = {k: frames[v] for k,v in zip(views,order)}
        positions = [stereo_point(mapped,calibrations,c,z_min=.735,z_max=.85) for c in colors]
        if all(positions):
            quality = sum(p["stereo_gap_m"] for p in positions)
            candidates.append((quality,order))
    return min(candidates,key=lambda x:x[0])[1] if candidates else None


def order_frames(frames, calibration, order):
    return {k:frames[v] for k,v in zip(calibration,order)}


def observed_near_tool(frames, calibrations, color, expected):
    """Use one agreeing shoulder ray if the other view loses the grasped object."""
    choices=[]
    for view, cal in calibrations.items():
        for origin, ray, area in rays(frames[view],cal,color):
            if abs(ray[2])<.10:
                continue
            scale=(expected[2]-origin[2])/ray[2]
            if scale<=0:
                continue
            point=origin+scale*ray
            error=float(np.linalg.norm(point-expected))
            if error<.045:
                choices.append((error,point,view,area))
    if not choices:
        return None
    error,point,view,_=min(choices,key=lambda x:x[0])
    return {"xyz":point,"tool_prior_gap_m":error,"single_view":view}


def locate_on_plane(frames, calibrations, color, height, bounds):
    """Project a visible color feature onto the known tabletop."""
    options=[]
    for view, cal in calibrations.items():
        for camera, ray, area in rays(frames[view],cal,color):
            if abs(ray[2])<.12:
                continue
            distance=(height-camera[2])/ray[2]
            point=camera+distance*ray
            if distance>0 and all(a<x<b for x,(a,b) in zip(point,bounds)):
                options.append((area,point,view))
    if not options:
        return None
    _,point,view=max(options,key=lambda x:x[0])
    return {"xyz":point,"single_view":view}
