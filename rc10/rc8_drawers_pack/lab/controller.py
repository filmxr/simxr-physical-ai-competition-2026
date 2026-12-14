"""One-shot shoulder RGB tabletop planner. All endpoints are native DROID eef_frame targets."""
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

ROUTES = {
    "Put the cube in the drawer and close the drawer": "cube",
    "Put the Lego in the open drawer and then close the drawer": "lego",
    "Pick the bottle and put it in the drawer": "bottle",
}
PROMPTS = {" ".join(k.lower().split()): v for k, v in ROUTES.items()}
# Landmark boxes in the lab shoulders, calibrated at 640x360. Two unrelated
# features must move consistently in the two different projections.
PATCHES = {
    "middle": ((260, 145, 364, 226), (240, 164, 310, 229)),
    "cube": ((170, 258, 228, 316), (229, 222, 251, 264)),
    "lego": ((175, 268, 223, 315), (231, 228, 251, 263)),
    "bottle": ((158, 187, 237, 318), (221, 185, 251, 268)),
}
# Visual alignment estimated from gripper placements and the earlier
# shoulder fit. Use relative motion since absolute stereo bias is substantial.
CALIBRATION = {
    "middle": (.53, .11, .31),
    "cube": (.515, .353, .14), "lego": (.515, .353, .13),
    "bottle": (.515, .353, .22),
}
DOWN = np.array([[0., -1., 0.], [-1., 0., 0.], [0., 0., -1.]])
HOME = np.array([.466, -.049, .709])
HOME_TURN = Rotation.from_matrix([[.9649, -.1758, .1952], [-.1679, -.9842, -.0562],
                                  [.202, .0214, -.9792]]).as_matrix() @ Rotation.from_euler('z',90,degrees=True).as_matrix()
ALONG = np.array([.16, .9871])
ACROSS = np.array([ALONG[1], -ALONG[0]])


@lru_cache(maxsize=1)
def references():
    with np.load(Path(__file__).with_name('features.npz'), allow_pickle=False) as data:
        return dict(data)


def decode(image):
    if isinstance(image, bytes):
        if not image:
            raise ValueError('Empty shoulder image')
        image = cv2.imdecode(np.frombuffer(image, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError('Bad shoulder JPEG')
        image = image[:, :, ::-1]
    if (not isinstance(image, np.ndarray) or image.dtype != np.uint8 or
            image.shape not in ((360,640,3), (720,1280,3))):
        raise ValueError("Expected 640x360 or 1280x720 RGB shoulders")
    return cv2.resize(image,(640,360),interpolation=cv2.INTER_AREA)


def background(rgb):
    # The curtains, room edges and fixed base stay clear of the drawer and payload.
    return cv2.resize(np.concatenate([rgb[0:240, :120],np.tile(rgb[:60,520:],(4,1,1))],axis=1),
                      (24,24),interpolation=cv2.INTER_AREA).astype(float)


def order(images):
    pair = tuple(decode(v) for v in images)
    if len(pair) != 2:
        raise ValueError("Need exactly two views")
    indices = []
    for image in pair:
        error = np.mean(abs(background(image) - references()['room']),axis=(1,2,3))
        if min(error)>12 or np.ptp(error)<23:
            raise ValueError('Wrong room or ambiguous shoulders')
        indices.append(int(np.argmin(error)))
    if indices[0]==indices[1]:
        raise ValueError('Duplicated shoulder')
    return pair[::-1] if indices[0] else pair, bool(indices[0])


def localize(pair, key):
    delta, quality = [], []
    for side, (image, rect) in enumerate(zip(pair,PATCHES[key])):
        x,y,r,b = rect
        sample = references()[key+str(side)]
        x0,y0 = x-22,y-20
        search = image[y0:b+20,x0:r+22]
        score = cv2.matchTemplate(search,sample,cv2.TM_CCOEFF_NORMED)
        _,peak,_,(u,v) = cv2.minMaxLoc(score)
        error = np.mean(abs(search[v:v+b-y,u:u+r-x].astype(float)-sample))
        # A target hidden by the drawer, clipped, or duplicated is unsafe.
        score[max(0,v-6):v+7,max(0,u-6):u+7] = -1
        if peak<.82 or error>15 or score.max()>.995*peak:
            raise ValueError(f'Uncertain {key} view {side}')
        delta.extend([u+x0-x,v+y0-y])
        quality.append(round(peak,4))
    jac = references()[key+'_jac']
    shift = np.linalg.lstsq(jac, delta, rcond=None)[0]
    if np.linalg.norm(jac@shift-delta)>3 or np.linalg.norm(shift)>.042:
        raise ValueError('Inconsistent stereo shift')
    return np.array(CALIBRATION[key][:2])+shift, quality


def down(degrees):
    return Rotation.from_euler('z',degrees,degrees=True).as_matrix() @ DOWN


class Trajectory:
    def __init__(self):
        self.xyz, self.rot = HOME.copy(), HOME_TURN
        self.steps = []

    def move(self, phase, xy, height, ticks, grip, yaw=0.):
        end = np.r_[xy,height]
        turn = down(yaw) if np.isscalar(yaw) else yaw
        s = np.arange(1,ticks+1,dtype=float)/ticks
        alpha = s*s*(3-2*s)
        rotations = Slerp([0,1], Rotation.from_matrix([self.rot,turn]))(alpha).as_matrix()
        for a,rotation in zip(alpha,rotations):
            self.steps.append((phase,self.xyz+a*(end-self.xyz),rotation,float(grip)))
        self.xyz, self.rot = end, turn

    def hold(self, phase, ticks, grip):
        self.move(phase,self.xyz[:2],self.xyz[2],ticks,grip,self.rot)


def shut(path, handle):
    # Keep the contact band at handle height. Pitch the wrist outward
    # about the pad so its housing clears the upper bar at full travel.
    pitch = np.deg2rad(17)
    turn = Rotation.from_rotvec(-pitch*np.r_[ACROSS, 0.]).as_matrix() @ down(-9)
    setback = .140*np.sin(pitch)*ALONG
    z = .456 - .140*(1 - np.cos(pitch))
    ready = handle + .066*ALONG + setback
    # At this pitch the wrist stays 58 mm outside the moving bar.
    # Keep ~2 mm of compliance at the end of the 225 mm rail.
    end = handle - (.225 - .058 - .002)*ALONG
    path.move('outside', ready, .565, 39, 1, turn)
    path.move('lineup', ready, z, 23, 1, turn)
    path.move('stroke', end + .045*ALONG, z, 56, 1, turn)
    path.move('seat', end, z, 22, 1, turn)
    path.hold('brake', 7, 1)
    path.move('withdraw', end + .095*ALONG, z, 20, 1, turn)
    path.move('clear', ready, .55, 30, 1, turn)


def place(path, kind, source, handle):
    tall = kind == 'bottle'
    # The bottle label spans the long side. Close across the thin
    # dimension below the shoulder, keeping the wrist over the cap.
    yaw = 90 if tall else 24
    grasp = {'cube': .280, 'lego': .271, 'bottle': .387}[kind]
    high = .705 if tall else .603
    target = handle - .127*ALONG
    path.move('approach', source, .49, 48, 0, yaw)
    path.move('descend', source, grasp, 33, 0, yaw)
    path.hold('close', 13, 1)
    if tall:
        # Finish lifting inboard, where there is more reach, while the
        # entire bottle is still outside the front lip.
        path.move('lift', source, .588, 46, 1, yaw)
        path.move('inward', source + .39*(target-source), high, 37, 1, 78)
    else:
        path.move('lift', source, high, 57, 1, 24)
    path.hold('crest', 6, 1)
    path.move('transfer', target, high, 57, 1, 57 if tall else -9)
    path.hold('align', 6, 1)
    # Let the arm settle before opening, then exit vertically above
    # the rail before changing pitch or starting the closing stroke.
    release = {'cube': .445, 'lego': .436, 'bottle': .552}[kind]
    path.move('lower', target, release, 34, 1, 57 if tall else -9)
    path.hold('lower', 5, 1)
    path.hold('release', 12, 0)
    path.move('retreat', target, .66 if tall else .597, 30, 0, 57 if tall else -9)
    if not tall:
        shut(path, handle)


def plan(prompt, images, *, bench=False):
    kind = PROMPTS.get(' '.join(str(prompt).lower().split()).rstrip('.!?'))
    if kind is None:
        raise ValueError('Unsupported instruction')
    if bench:
        # A separate, explicitly selected camera rig. Never try the bench
        # calibration on an observation rejected by the lab gate.
        from .bench import observe
        swapped, observations = observe(images,kind)
    else:
        pair, swapped = order(images)
    path = Trajectory()
    info = dict(kind=kind,swapped=swapped)
    def locate(name):
        xy, confidence = observations[name] if bench else localize(pair,name)
        info[name] = dict(xy=xy.tolist(),confidence=confidence)
        return xy
    place(path,kind,locate(kind),locate('middle'))
    path.hold('settle',24,path.steps[-1][-1])
    return info,path.steps
