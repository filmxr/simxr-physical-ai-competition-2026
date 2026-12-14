"""MolmoSpaces shoulder RGB to RC7 pick phases. All positions are in the arm frame."""
import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).parent
views = ('droid_shoulder_light_randomization', 'right_shoulder_camera')
PROMPT = 'Pick up the red white striped teacup and place it in or on the purple ceramic bowl'
prompts = {'seat': PROMPT.lower()}
CUP = ((258,244),(285,166))
BOWL = ((258,316),(234,175))


def _thumb(image):
    return cv2.resize(image,(32,18),interpolation=cv2.INTER_AREA).astype(np.float32)


@lru_cache(maxsize=1)
def _reference():
    pair = []
    for i in range(2):
        im = cv2.imread(str(ROOT / f'seat{i}.jpg'))
        if im is None or im.shape != (360,640,3):
            raise ValueError('Missing reference')
        pair.append(cv2.resize(im,(624,352))[:,:,::-1].copy())
    return pair, np.stack([_thumb(im) for im in pair]), json.loads((ROOT/'rig.json').read_text())


def shoulders(images):
    if not isinstance(images,dict):
        raise ValueError('Expected paired RGB')
    pair = [images.get(k) for k in views]
    if not all(isinstance(im,np.ndarray) and im.shape==(352,624,3) and im.dtype==np.uint8 for im in pair):
        raise ValueError('Invalid shoulder pair')
    obs = np.stack([_thumb(im) for im in pair])
    ref = _reference()[1]
    normal, reverse = [np.abs(v - ref).mean(axis=(1,2,3)) for v in (obs,obs[::-1])]
    flip = bool(normal.sum() > reverse.sum())
    if max(reverse if flip else normal) > 14 or abs(normal.sum()-reverse.sum()) < 20:
        raise ValueError('Unrecognized or ambiguous shoulders')
    return pair[::-1] if flip else pair, flip


def _stereo(pair, marks, radii):
    mat, rhs = [], []
    refs, _, rig = _reference()
    for i, (im, ref, (x,y), radius) in enumerate(zip(pair,refs,marks,radii)):
        search = 13
        x0,x1 = x-radius,x+radius+1
        y0,y1 = y-radius,min(352-search,y+radius+1)
        patch = ref[y0:y1,x0:x1]
        roi = im[y0-search:y1+search,x0-search:x1+search]
        match = cv2.matchTemplate(roi,patch,cv2.TM_CCOEFF_NORMED)
        _,score,_,(a,b) = cv2.minMaxLoc(match)
        crop = roi[b:b+patch.shape[0],a:a+patch.shape[1]]
        if score < .62 or cv2.absdiff(crop,patch).mean() > 19 or crop.std() < 5:
            raise ValueError('Uncertain visual landmark')
        if marks == BOWL:
            r,g,blue = cv2.split(crop)
            if np.count_nonzero((r>36)&(blue>36)&(g<24)) < 100:
                raise ValueError('Purple rim missing')
        raw,fov = rig[views[i]]
        T = np.asarray(raw)
        u,v = x+a-search,y+b-search
        ray = T[:3,:3] @ [u-311.5,v-175.5,176/np.tan(np.deg2rad(fov/2))]
        P = np.eye(3)-np.outer(ray,ray)/(ray@ray)
        mat.extend(P)
        rhs.extend(P@T[:3,3])
    point = np.linalg.lstsq(mat,rhs,rcond=None)[0]
    if np.linalg.norm(mat@point-rhs) > .016:
        raise ValueError('Inconsistent stereo rays')
    return point


def plan_prompt(prompt,images,start):
    text = ' '.join(prompt.lower().split()).rstrip('.!?') if isinstance(prompt,str) else ''
    if text != PROMPT.lower() or np.shape(start)!=(4,4) or not np.isfinite(start).all():
        raise ValueError('Unsupported instruction or pose')
    pair,_ = shoulders(images)
    center = _stereo(pair,CUP,(20,13))
    target = _stereo(pair,BOWL,(29,19))
    if not .18 < np.linalg.norm(center-target) < .31 or max(abs(center[2]),abs(target[2]))>.039:
        raise ValueError('Unrecognized support geometry')
    # The flared lip is wider than the open jaws. Pinch its near wall,
    # leaving the handle on the other side. Carry the centre over the bowl.
    axis = np.array([1.,0.,0.])
    if axis @ start[:3,1] < 0:
        axis = -axis
    down = [0.,0.,-1.]
    R = np.stack([np.cross(axis,down),axis,down],axis=1)
    grasp = center + [-.056,0.,-.026]
    release = target + [-.056,0.,.084]
    z = max(grasp[2]+.186,release[2]+.06)
    raised = np.array([*grasp[:2],z])
    over = np.array([*release[:2],z])
    return [
        ('approach',grasp+[0.,0.,.135],R,0,52),
        ('down',grasp,R,0,38),
        ('close',grasp,R,1,16),
        ('lift',raised,R,1,42),
        ('carry',over,R,1,34),
        ('lower',release,R,1,20),
        ('release',release,R,0,15),
        ('hold',over,R,0,320),
    ]
