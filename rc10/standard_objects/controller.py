"""Calibrated stereo plans for the RC7 pick playback module.

Only the prompt, the two RGB images and the measured hand transform enter
the planner. The reference manifest is restricted at packaging time.
"""
from functools import lru_cache
import json
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).parent
views = ("droid_shoulder_light_randomization", "right_shoulder_camera")
prompts = json.loads((ROOT / "prompts.json").read_text())

# Stereo pixels of source and landing site, pinch axis from +x in degrees,
# grasp-site correction in mm, lift above grasp and release above rim in mm.
PICKS = {
    # Pinch both leaves about 57 mm up the bisector from the spine.
    "card": (((292,92),(234,130)), ((219,267),(159,164)), -45, (40,41,-37), 118, 137),
    "mosaic": (((264,216),(323,195)), ((228,232),(293,174)), -6, (-5,-9,-17), 159, 50),
}


def _thumb(image):
    return cv2.resize(image,(32,18),interpolation=cv2.INTER_AREA).astype(np.float32)


@lru_cache(maxsize=6)
def _reference(tag):
    pair = []
    for view in views:
        im = cv2.imread(str(ROOT / f"{tag}-{view}.png"))
        if im is None or im.shape != (352,624,3):
            raise ValueError("Missing shoulder reference")
        pair.append(cv2.cvtColor(im,cv2.COLOR_BGR2RGB))
    cal = json.loads((ROOT / f"{tag}.json").read_text())
    return pair, np.stack([_thumb(im) for im in pair]), cal


def _match(images):
    if not isinstance(images,dict):
        raise ValueError("Two shoulder frames required")
    pair = [images.get(k) for k in views]
    if not all(isinstance(im,np.ndarray) and im.shape==(352,624,3) and im.dtype==np.uint8 for im in pair):
        raise ValueError("Invalid shoulder pair")
    obs = np.stack([_thumb(im) for im in pair])
    scores = []
    for tag in prompts:
        ref = _reference(tag)[1]
        for flip in (False,True):
            e = np.abs((obs[::-1] if flip else obs)-ref).mean(axis=(1,2,3))
            scores.append((float(e.sum()),tag,flip,float(e.max())))
    if not scores:
        raise ValueError("No active references")
    scores.sort()
    total, tag, flip, worst = scores[0]
    if total > 30 or worst > 17 or scores[1][0]-total < 10:
        raise ValueError("Unrecognized or ambiguous shoulders")
    return tag, pair[::-1] if flip else pair


def route(images):
    return _match(images)[0]


def _align(im, ref, mark, radius, search=18):
    x,y = map(round,mark)
    x0,x1 = max(search,x-radius),min(624-search,x+radius+1)
    y0,y1 = max(search,y-radius),min(352-search,y+radius+1)
    patch = ref[y0:y1,x0:x1]
    roi = im[y0-search:y1+search,x0-search:x1+search]
    response = cv2.matchTemplate(roi,patch,cv2.TM_CCOEFF_NORMED)
    _,score,_,(a,b) = cv2.minMaxLoc(response)
    if score < .53:
        raise ValueError("Uncertain visual landmark")
    delta = np.array([a-search,b-search])
    return delta,score


def _ray(tag, view, pixel):
    raw,fov = _reference(tag)[2][views[view]]
    T = np.asarray(raw)
    u,v = pixel
    ray = T[:3,:3] @ [u-311.5,v-175.5,176/np.tan(np.deg2rad(fov/2))]
    return T[:3,3],ray


def _stereo(tag, pair, pixels, radius):
    mat,rhs = [],[]
    for i,(im,ref,mark) in enumerate(zip(pair,_reference(tag)[0],pixels)):
        delta,score = _align(im,ref,mark,radius)
        origin,ray = _ray(tag,i,mark+delta)
        P = np.eye(3)-np.outer(ray,ray)/(ray@ray)
        mat.extend(P)
        rhs.extend(P@origin)
    point = np.linalg.lstsq(mat,rhs,rcond=None)[0]
    errors = np.linalg.norm((mat@point-rhs).reshape(2,3),axis=1)
    if max(errors)>.012:
        raise ValueError("Inconsistent stereo rays")
    return point


def _transfer(tag,pair,start):
    marks,rim,angle,bias,clearance,drop = PICKS[tag]
    p = _stereo(tag,pair,marks,19) + np.asarray(bias)*.001
    target = _stereo(tag,pair,rim,44)
    if tag=="card":
        # The open leaves extend past the fold. Center their base over the
        # tray and release above the lip instead of driving it into the rim.
        target = target - [.054,.054,0]
    a = np.deg2rad(angle)
    c = np.array([np.cos(a),np.sin(a),0])
    if c @ start[:3,1] < 0:
        c = -c
    down = [0.,0.,-1.]
    if tag == "mosaic":
        # The pitched approach stopped above the counter. Stay vertical
        # and approach the narrower end clear of the adjacent clutter.
        target = target - [.004,.017,0]
    R = np.stack([np.cross(c,down),c,down],axis=1)
    release = target + [0,0,drop*.001]
    z = max(p[2]+clearance*.001,release[2]+.04)
    high = np.array([*p[:2],z])
    over = np.array([*target[:2],z])
    approach = p+[0,0,.135]
    plan = [
        ("approach",approach,R,0,52),
        ("down",p,R,0,38),
        ("close",p,R,1,16),
        ("lift",high,R,1,42),
        ("carry",over,R,1,34),
        ("lower",release,R,1,20),
        ("release",release,R,0,15),
        ("hold",over,R,0,320),
    ]
    if tag == "mosaic":
        # Load the bevel for only a few ticks. A long dwell followed by a
        # separate lift gave the tapered piece time to rotate out of the jaws.
        plan[2] = ("close",p,R,1,5)
        plan[3] = ("arc",high,R,1,24)
    return plan


def pick_steps(session, phases, tool, joint_row):
    import timing_pick
    if phases[3][0] != "arc":
        yield from timing_pick.pick_steps(session,phases,tool,joint_row)
        return
    # Retain the RC7 bounded approach and close. Move up and over the lip
    # in one reply, with the largest lateral advance above the lip.
    program = timing_pick.pick_steps(session,phases,tool,joint_row)
    for chunk in program:
        yield chunk
        if chunk[-1,7]:
            break
    last = chunk[-1]
    q = session.q.copy()
    p, R = phases[1][1:3]
    high, over = phases[3][1], phases[4][1]
    rows = []
    for i in range(1,21):
        u = np.clip((i-3)/10.,0.,1.)
        goal = p + (high-p)*min(1.,i/8.) + (over-high)*(u*u*(3-2*u))
        row = joint_row(q,tool,goal,R,1.)[0]
        d = row[:7] - last[:7]
        row[:7] = last[:7] + d*min(1.,.149/max(1e-8,np.abs(d).max()))
        rows.append(row)
        q += .48*(row[:7]-q)
        last = row
    yield np.stack(rows)
    yield from timing_pick.pick_steps(session,phases[4:],tool,joint_row)


def plan_prompt(prompt,images,start):
    text = " ".join(prompt.lower().split()).rstrip(".!?") if isinstance(prompt,str) else ""
    if text not in prompts.values():
        raise ValueError("Unsupported instruction")
    tag,pair = _match(images)
    if text != prompts[tag]:
        raise ValueError("Instruction and shoulder pair disagree")
    return _transfer(tag,pair,start)
