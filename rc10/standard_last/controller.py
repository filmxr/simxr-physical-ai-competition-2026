"""Calibrated stereo plans for the RC7 pick and drawer playback modules.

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
    "table": (((300,119),(322,119)), ((384,143),(363,211)), 0, (0,0,-32), 160, 220),
    "counter": (((333,140),(281,136)), ((407,174),(309,248)), 0, (0,0,-32), 160, 220),
    "tin": (((334,186),(374,176)), ((341,230),(256,178)), -40, (1,1,-31), 150, 56),
    # Pinch both leaves about 57 mm up the bisector from the spine.
    "card": (((292,92),(234,130)), ((219,267),(159,164)), -45, (40,41,-37), 118, 137),
    "mosaic": (((264,216),(323,195)), ((228,232),(293,174)), -6, (-5,-11,-22), 155, 50),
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
        if tag=="tin" and score>.85 and max(abs(delta))<=2:
            delta = np.zeros(2)  # Small motion of the seat during warmup.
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
    target = _stereo(tag,pair,rim,52 if tag=="tin" else 44)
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
    if tag == "table":
        plan[4] = ("glide",over,R,1,60)
    if tag == "tin":
        plan[1] = ("slide",p,R,0,38)
    return plan


def _stroke(session, last, points, rotation, tool, joint_row):
    """A short Cartesian stroke. Refresh the seed at each camera request."""
    q = session.q.copy()
    rows = []
    for xyz, grip in points:
        row = joint_row(q,tool,xyz,rotation,grip)[0]
        if np.max(np.abs(row[:7]-last[:7])) > .150001:
            raise ValueError("Contact stroke exceeds joint step")
        rows.append(row)
        q += .48*(row[:7]-q)
        last = row
    return np.stack(rows)


def _slide(p):
    # The seat arrests the open hand about 50 mm above the nominal pinch.
    # Follow the lateral deflection before closing. Offsets in arm-base mm
    # from the stereo landmark, fitted to the earlier measured servo descent.
    knots = np.array([
        [0,0,0,135], [1,-.7,.5,119.5], [10,-.3,.4,49], [11,-.2,.3,41],
        [12,.2,0,34.2], [15,7.5,-3.6,33], [18,10.6,-5.8,32.8],
        [23,13.2,-7.5,32.5], [30,14.3,-8.2,32.2],
        [31,12.4,-7.2,27.6], [32,12.1,-6.4,25.2], [35,15.7,-6.2,24.1],
        [38,16.7,-4.9,23.9], [39,6,-1.7,8.5], [41,5.1,-1.2,7],
        [45,4.6,-1.2,6.5],
    ])
    # The scheduler repeats the first row. Keep the extra tick on a dwell.
    for samples in (range(27), range(30,55)):
        offsets = np.stack([np.interp(samples,knots[:,0],v) for v in knots[:,1:].T],axis=1)
        yield [(p+.001*d,float(i>=39)) for d,i in zip(offsets,samples)]


def pick_steps(session, phases, tool, joint_row):
    """Use RC7 for ordinary strokes and isolate the two contact corrections."""
    import timing_pick
    from pose_ik import panda_flange

    program = timing_pick.pick_steps(session,phases,tool,joint_row)
    slide = phases[1][0]=="slide"
    if not slide and phases[4][0]!="glide":
        yield from program
        return
    # Approach, pinch and lift each fit a single RC7 reply on these starts.
    # Check that each has reached its commanded endpoint before continuing.
    for index,grip in ([(0,0)] if slide else [(0,0),(1,1),(3,1)]):
        chunk = next(program)
        last = chunk[-1]
        goal = phases[index]
        pose = panda_flange(last[:7].astype(float)) @ tool
        if (np.linalg.norm(pose[:3,3]-goal[1])>.004 or
                np.linalg.norm(pose[:3,:3]-goal[2])>.06 or last[7]!=grip):
            raise ValueError("Incomplete approach to contact stroke")
        yield chunk

    if slide:
        for points in _slide(phases[1][1]):
            chunk = _stroke(session,last,points,phases[1][2],tool,joint_row)
            last = chunk[-1]
            yield chunk
        rest = phases[3:]
    else:
        # Reduce lateral swing at the bowl. Use two eased half strokes with
        # stationary endpoints, then let the base settle before opening.
        high,over = phases[3][1],phases[4][1]
        for a,b in ((high,(high+over)/2),((high+over)/2,over)):
            points = [(a+(b-a)*t*t*(3-2*t),1.) for t in np.linspace(0,1,30)]
            chunk = _stroke(session,last,points,phases[4][2],tool,joint_row)
            last = chunk[-1]
            yield chunk
        rest = [phases[5],*phases[5:]]
    for chunk in timing_pick.pick_steps(session,rest,tool,joint_row):
        if np.max(np.abs(chunk[0,:7]-last[:7]))>.150001:
            raise ValueError("Discontinuous contact exit")
        yield chunk
        last = chunk[-1]


def _drawer(pair,start):
    # Register the cabinet at two corners below the moving wrist. Use those
    # shifts for both ends of the bright U-shaped pull. The adjacent shut
    # drawer provides a second reference for the final pressing plane.
    ref = _reference("drawer")[0]
    shifts = [_align(im,r,point,28,12)[0] for im,r,point in
              zip(pair,ref,[(306,265),(211,166)])]
    def handle(left,right):
        A,b = [],[]
        for i,pixel in enumerate((left,right)):
            origin,d = _ray("drawer",i,shifts[i]+pixel)
            P = np.eye(3)-np.outer(d,d)/(d@d)
            A.extend(P)
            b.extend(P@origin)
        point = np.linalg.lstsq(A,b,rcond=None)[0]
        if np.linalg.norm(A@point-b)>.012:
            raise ValueError("Inconsistent handle rays")
        return point
    a = handle((402,136),(194,121))
    b = handle((409,126),(209,125))
    center = (a+b)/2
    tangent = a-b
    tangent[2] = 0
    if not .045 < np.linalg.norm(tangent) < .085:
        raise ValueError("Uncertain pull width")
    tangent /= np.linalg.norm(tangent)
    normal = np.cross(tangent,[0.,0.,1.])
    # The closed pull is viewed at a grazing angle. Intersect its ray
    # with the height of the near pull instead of using a noisy disparity.
    origin,d = _ray("drawer",0,shifts[0]+(40,243))
    closed = origin + d*((center[2]-origin[2])/d[2])
    travel = (closed-center)@normal
    if not .16 < travel < .29:
        raise ValueError("Ambiguous drawer depth")
    # Push the flat panel to the side of the handle with the fingers shut.
    # Take up 45 mm of handle standoff and leave room for the contact pad.
    angle = np.deg2rad(40.)
    forward = np.sin(angle)*normal - [0.,0.,np.cos(angle)]
    R = np.stack([np.cross(tangent,forward),tangent,forward],axis=1)
    if (R[:,:2]*start[:3,:2]).sum()<0:
        R[:,:2] *= -1
    before = center+.128*tangent-.042*normal-[0.,0.,.016]
    distance = travel+.042+.045-.016
    stroke = np.r_[np.linspace(.003,distance-.052,40),np.linspace(distance-.049,distance,19)]
    phases = [("approach",before,R,1.,54)]
    phases.extend(("press",before+s*normal,R,1.,1) for s in stroke)
    return phases+[("hold",before+distance*normal,R,1.,320)]


def plan_prompt(prompt,images,start):
    text = " ".join(prompt.lower().split()).rstrip(".!?") if isinstance(prompt,str) else ""
    if text not in prompts.values():
        raise ValueError("Unsupported instruction")
    tag,pair = _match(images)
    if text != prompts[tag]:
        raise ValueError("Instruction and shoulder pair disagree")
    if tag == 'drawer':
        return _drawer(pair,start)
    return _transfer(tag,pair,start)
