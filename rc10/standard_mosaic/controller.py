"""Locate the mosaic and bowl in calibrated RGB, then clear the lip and regrasp."""
from functools import lru_cache
import json
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).parent
views = ("droid_shoulder_light_randomization", "right_shoulder_camera")
PROMPT = "pick up the colorful mosaic and place it on the bowl"
SOURCE = ((264,216),(323,195))
RIM = ((228,232),(293,174))


def _thumb(image):
    return cv2.resize(image,(32,18),interpolation=cv2.INTER_AREA).astype(np.float32)


@lru_cache(maxsize=1)
def _reference():
    pair = []
    for view in views:
        im = cv2.imread(str(ROOT / f"mosaic-{view}.png"))
        if im is None or im.shape != (352,624,3):
            raise ValueError("Missing shoulder reference")
        pair.append(cv2.cvtColor(im,cv2.COLOR_BGR2RGB))
    cal = json.loads((ROOT / f"mosaic.json").read_text())
    return pair, np.stack([_thumb(im) for im in pair]), cal


def _match(images):
    if not isinstance(images,dict):
        raise ValueError("Two shoulder frames required")
    pair = [images.get(k) for k in views]
    if not all(isinstance(im,np.ndarray) and im.shape==(352,624,3) and im.dtype==np.uint8 for im in pair):
        raise ValueError("Invalid shoulder pair")
    obs = np.stack([_thumb(im) for im in pair])
    ref = _reference()[1]
    normal = np.abs(obs-ref).mean(axis=(1,2,3))
    reverse = np.abs(obs[::-1]-ref).mean(axis=(1,2,3))
    error = normal if normal.sum() < reverse.sum() else reverse
    if error.sum() > 30 or error.max() > 17 or abs(normal.sum()-reverse.sum()) < 10:
        raise ValueError("Unrecognized or ambiguous shoulders")
    return pair if error is normal else pair[::-1]


def _align(im, ref, mark, radius, search=18):
    x,y = map(round,mark)
    x0,x1 = max(search,x-radius),min(624-search,x+radius+1)
    y0,y1 = max(search,y-radius),min(352-search,y+radius+1)
    patch = ref[y0:y1,x0:x1]
    roi = im[y0-search:y1+search,x0-search:x1+search]
    response = cv2.matchTemplate(roi,patch,cv2.TM_CCOEFF_NORMED)
    _,score,_,(a,b) = cv2.minMaxLoc(response)
    if not np.isfinite(score) or score < .72:
        raise ValueError("Uncertain visual landmark")
    delta = np.array([a-search,b-search])
    if np.abs(delta).max() > 4:
        raise ValueError("Landmark moved outside calibrated area")
    # The counter and rim can dominate a large search window even when
    # the small tile itself is covered. Verify the center independently.
    r = 8 if radius == 19 else 14
    u, v = x + delta[0], y + delta[1]
    core = im[v-r:v+r+1, u-r:u+r+1]
    template = ref[y-r:y+r+1, x-r:x+r+1]
    corr = cv2.matchTemplate(core, template, cv2.TM_CCOEFF_NORMED)[0,0]
    if not np.isfinite(corr) or corr < .80 or np.abs(core.astype(float)-template).mean() > 19:
        raise ValueError("Occluded landmark")
    return delta


def _ray(view, pixel):
    raw,fov = _reference()[2][views[view]]
    T = np.asarray(raw)
    u,v = pixel
    ray = T[:3,:3] @ [u-311.5,v-175.5,176/np.tan(np.deg2rad(fov/2))]
    return T[:3,3],ray


def _stereo(pair, pixels, radius):
    mat,rhs = [],[]
    for i,(im,ref,mark) in enumerate(zip(pair,_reference()[0],pixels)):
        delta = _align(im,ref,mark,radius)
        origin,ray = _ray(i,mark+delta)
        P = np.eye(3)-np.outer(ray,ray)/(ray@ray)
        mat.extend(P)
        rhs.extend(P@origin)
    point = np.linalg.lstsq(mat,rhs,rcond=None)[0]
    errors = np.linalg.norm((mat@point-rhs).reshape(2,3),axis=1)
    if max(errors)>.012:
        raise ValueError("Inconsistent stereo rays")
    return point


def plan_prompt(prompt, images, start):
    if not isinstance(prompt, str) or " ".join(prompt.lower().split()).rstrip(".!?") != PROMPT:
        raise ValueError("Unsupported instruction")
    pair = _match(images)
    src = _stereo(pair, SOURCE, 19)
    rim = _stereo(pair, RIM, 44)
    if np.linalg.norm(src-[.605,.073,.065]) > .012 or np.linalg.norm(rim-[.575,.236,.121]) > .015:
        raise ValueError("Uncertain pickup geometry")
    # Load the narrow end, keeping the open jaws clear of the bowl.
    near = src + [-.010,-.022,-.023]
    entry = vertical(-9)
    if entry[:,1] @ start[:3,1] < .6:
        raise ValueError("Unexpected arm posture")
    draw = .044 * entry[:,0]
    away = near + draw
    # Approach the upper band. Only the narrow edges of the pads fit
    # near the balance line. Leave room below the pinch for a small roll.
    pinch = src + draw + [-.0087, .0032, .0003]
    R = vertical(-11)
    # Keep the carry independent of the seating stroke. The far edge
    # loads first. Move a little toward the taper as that edge settles.
    above_rim = rim + [-.006,-.009,.031]
    high = np.r_[pinch[:2], above_rim[2]+.090]
    over = np.r_[above_rim[:2], high[2]]
    release = above_rim
    return [
        ("approach",near+[0,0,.135],entry,0,52),
        ("down",near,entry,0,38),
        ("close",near,entry,1,6),
        ("down",away,entry,1,12),
        ("release",away,entry,0,12),
        ("lift",away+[0,0,.123],entry,0,32),
        ("turn",pinch+[0,0,.105],R,0,54),
        ("down",pinch,R,0,35),
        ("close",pinch,R,1,8),
        ("lift",high,R,1,40),
        ("carry",over,R,1,34),
        ("lower",release,R,1,29),
        ("release",release,R,0,15),
        ("hold",over+[0,0,.05],R,0,320),
    ]


def vertical(degrees):
    a = np.deg2rad(degrees)
    jaw = np.array([-np.cos(a), -np.sin(a), 0.])
    down = np.array([0.,0.,-1.])
    return np.stack([np.cross(jaw,down),jaw,down],axis=1)


def wrist_rgb(session):
    session.wrist_read = True
    image = session.wrist_image
    if isinstance(image, bytes):
        raw = cv2.imdecode(np.frombuffer(image, np.uint8), cv2.IMREAD_COLOR)
        image = None if raw is None else raw[:,:,::-1]
    if (not isinstance(image,np.ndarray) or image.ndim!=3 or image.shape[-1]!=3
            or image.dtype!=np.uint8 or min(image.shape[:2]) < 100):
        raise ValueError("Invalid wrist RGB")
    return image


def wrist_face(session):
    """Count ochre/red tile and blue inlay pixels outside the finger base."""
    image = wrist_rgb(session)
    patch = cv2.resize(image,(312,176),interpolation=cv2.INTER_AREA)[:155,132:303]
    red, green, blue = patch.astype(np.int16).transpose(2,0,1)
    warm = (red>53)&(100*(red-blue)>21*red)&(100*(red-green)>5*red)&(green>35)
    cool = (blue>30)&(100*(blue-red)>11*blue)&(100*(blue-green)>3*blue)
    mask=cv2.morphologyEx((warm|cool).astype(np.uint8),cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    # Exclude the orange floor exposed in the lower left.
    mask[95:,:25]=0
    y,x=np.where(mask)
    if len(y)<60:
        return np.zeros(5)
    upper = np.where((mask!=0)&cool)
    return np.array([len(y),np.median(x),np.percentile(y,5),len(upper[0]),
                     np.median(upper[0]) if len(upper[0])>50 else -1])


def assess(reference, now):
    if reference[0] < 160 or now[0] < .125*reference[0] or abs(now[1]-reference[1])>55:
        return None
    # When the far edge rolls down, the visible blue stripe becomes
    # foreshortened. Follow that rotation while the tile is supported.
    shrink = 1.-now[3]/max(reference[3],1.)
    shift = now[2]-reference[2]
    return float(np.clip(max(0.,shrink-.05)*16.+max(0.,shift-5.)*.18,0.,13.))


def retained(before, after):
    """Choose a shallow exit if the stripe and face stayed fixed in the jaws."""
    # A supported release near the bowl can leave most of the blue visible.
    # A ten-pixel shift of the face was enough to indicate separation.
    return bool(before[3]>160 and .90*before[3]<after[3]<1.10*before[3] and
                abs(before[4]-after[4])<5 and abs(before[1]-after[1])<6)


def stripe(image):
    """Inlay center in the full wrist JPEG. Avoid selecting just one blue tile."""
    patch = cv2.resize(image,(640,360))[100:240,360:540]
    red, green, blue = patch.astype(np.int16).transpose(2,0,1)
    y,x = np.where((blue>30)&(100*(blue-red)>11*blue)&(100*(blue-green)>3*blue))
    if not 3000 <= len(x) <= 7400 or np.ptp(x) < 70:
        return None
    return np.array([x.mean()+360., y.mean()+100.])


def release_target(base, R, center, closures):
    """Keep more room above the bowl when the upper bevel spans the open pads."""
    # Median of the last lift and carry samples rejects a single transient.
    # The normalized joint measurement is a proxy for spare opening travel.
    # On a near-full span the tile can catch again if pressed into the bowl.
    spare = np.clip((np.median(closures)-.0205)/.003, 0., 1.)
    depth = spare*spare*(3.-2.*spare)
    goal = base + depth*(.006*R[:,0] - [0.,0.,.008])
    if center is not None:
        # Linearized wrist projection at the inlay, in mm per JPEG pixel.
        # Subtract measured displacement from the nominal held position.
        du,dv = center - [462.5,160.]
        error = np.array([-.006*du+.350*dv, -.330*du-.044*dv])
        goal -= .001 * (R[:,:2] @ np.clip(error,-3.,3.))
    return goal


def pick_steps(session, phases, tool, joint_row):
    import timing_pick
    from pose_ik import panda_flange
    from scipy.spatial.transform import Rotation
    # The first IK seed is measured after settling. The preceding command
    # can differ slightly from that measurement on a shifted arm start.
    previous = session.settle_command
    for chunk in timing_pick.pick_steps(session, phases, tool, joint_row):
        for row in chunk:
            delta = row[:7].astype(float)-previous
            if np.abs(delta).max()>.1500005:
                row[:7] = previous+np.clip(delta,-.15,.15)
            previous = row[:7].astype(float)
        yield chunk
        target = panda_flange(chunk[-1,:7].astype(float)) @ tool
        measured = panda_flange(session.q) @ tool
        if np.linalg.norm(target[:3,3]-measured[:3,3])>.023 or np.linalg.norm(target[:3,:3]-measured[:3,:3])>.30:
            while True:
                yield np.repeat(chunk[-1:],32,axis=0)
        if chunk[-1,7] and np.linalg.norm(target[:3,3]-phases[7][1]) < .004:
            break

    last = chunk[-1]
    pos = measured[:3,3].copy()
    anchor = pos.copy()
    R = phases[7][2]
    roll = 0.
    def go(goal, degrees, count, grip=1., seating=False):
        nonlocal last,pos,roll
        rows = [last]
        q = session.q.copy()
        for u in np.linspace(0.,1.,count+1)[1:]:
            # End the seating stroke at zero velocity and acceleration.
            # Ease toward the narrow end over the last 20 mm of descent.
            if seating:
                w = u*u*(6-u*(8-3*u))
                v = np.clip((w-.8)/.2,0.,1.)
                point = pos + (goal-pos)*[v*v*(3-2*v),v*v*(3-2*v),w]
            else:
                w = u*u*(3-2*u)
                point = pos+w*(goal-pos)
            angle = np.deg2rad(roll+w*(degrees-roll))
            rot = Rotation.from_rotvec(R[:,1]*angle).as_matrix()@R
            row = joint_row(q,tool,point,rot,grip)[0]
            diff = row[:7]-last[:7]
            row[:7] = last[:7]+diff*min(1.,.148/max(1e-8,np.abs(diff).max()))
            q += .48*(row[:7]-q)
            rows.append(row)
            last = row
        pos,roll = goal,degrees
        return np.stack(rows+[last]*2)

    before_open = None
    ref = wrist_face(session)
    closure_track = []
    hidden = 0
    for rise,n in ((.006,6),(.016,7),(.028,8),(.040,8),(.054,9),(.075,10),(.114,12),(.175,16)):
        now = wrist_face(session)
        correction = assess(ref,now)
        hidden = hidden+1 if correction is None else 0
        if hidden >= 2 or ref[0]<160:
            break
        if correction is None:
            # One shadowed frame can occur as the face turns. Keep the
            # current tilt and ask for another wrist image after the stroke.
            correction = roll
        roll_goal = np.clip(correction,roll-3.,roll+4.)
        offset = -.005*np.sin(np.deg2rad(roll_goal))*R[:,0]
        yield go(anchor+[0,0,rise]+offset,roll_goal,n)
        closure_track.append(session.measured_grip)
    else:
        if assess(ref,wrist_face(session)) is not None:
            yield go(phases[10][1],roll,29)
            closure_track.append(session.measured_grip)
            target = release_target(phases[11][1], R, stripe(wrist_rgb(session)), closure_track[-3:])
            yield go(target,roll,phases[11][4],seating=True)
            before_open = wrist_face(session)
    last = last.copy()
    last[7] = 0.
    yield np.repeat(last[None,:],12,axis=0)
    if before_open is not None:
        # Never push back into the bowl after opening. Unload the broad
        # edges by sliding toward the narrow end if the inlay stayed put.
        # Otherwise ease straight up. Keep the roll fixed until clear.
        if retained(before_open,wrist_face(session)):
            clearance = .014*R[:,0] + [0,0,.005]
        else:
            clearance = np.array([0.,0.,.022])
        yield go(pos+clearance,roll,12,0.)
    yield go(np.r_[pos[:2],phases[-1][1][2]],0.,28,0.)
    while True:
        yield np.repeat(last[None,:],32,axis=0)
