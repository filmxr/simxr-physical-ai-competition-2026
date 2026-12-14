"""One-shot shoulder RGB tabletop planner. All endpoints are native DROID eef_frame targets."""
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

ROUTES = {
    "Close the top drawer": "top",
    "Put the cube in the drawer and close the drawer": "cube",
    "Put the Lego in the open drawer and then close the drawer": "lego",
    "Pick the bottle and put it in the drawer": "bottle",
    "Remove the lid from the storage box and put it on the table": "lid",
    "Open the book": "book",
}
PROMPTS = {" ".join(k.lower().split()): v for k, v in ROUTES.items()}
# Landmark boxes in the lab shoulders, calibrated at 640x360. Two unrelated
# features must move consistently in the two different projections.
PATCHES = {
    "top": ((260, 89, 362, 168), (240, 109, 309, 191)),
    "middle": ((260, 145, 364, 226), (240, 164, 310, 229)),
    "cube": ((170, 258, 228, 316), (229, 222, 251, 264)),
    "lego": ((175, 268, 223, 315), (231, 228, 251, 263)),
    "bottle": ((158, 187, 237, 318), (221, 185, 251, 268)),
    "lid": ((335, 170, 515, 279), (278, 220, 520, 325)),
    "book": ((366, 217, 464, 271), (331, 298, 464, 355)),
}
# Visual alignment estimated from gripper placements and the earlier
# shoulder fit. Use relative motion since absolute stereo bias is substantial.
CALIBRATION = {
    "top": (.53, .11, .45), "middle": (.53, .11, .31),
    "cube": (.515, .353, .14), "lego": (.515, .353, .13),
    "bottle": (.515, .353, .22), "lid": (.43, -.27, .24),
    "book": (.43, -.27, .13),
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
        image = cv2.imdecode(np.frombuffer(image, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError('Bad shoulder JPEG')
        image = image[:, :, ::-1]
    if (not isinstance(image, np.ndarray) or image.dtype != np.uint8 or
            image.shape not in ((360,640,3), (720,1280,3))):
        raise ValueError("Expected 640x360 or 1280x720 RGB shoulders")
    return cv2.resize(image,(640,360),interpolation=cv2.INTER_AREA)


def background(rgb):
    # The curtains, room edges and fixed base stay clear of all six targets.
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


def shut(path, handle, top):
    # Closed pad ends bear against the bar. Stop at the closed plane and
    # retract along the rail before lifting, so the wrist clears the next bar.
    z = .593 if top else .456
    ready = handle + .066*ALONG
    end = handle - .204*ALONG
    path.move('outside', ready, z+.076, 36, 1, -9)
    path.move('lineup', ready, z, 17, 1, -9)
    path.move('stroke', end, z, 67, 1, -9)
    path.hold('brake', 6, 1)
    path.move('withdraw',end+.095*ALONG,z,20,1,-9)
    path.move('clear',ready,z+.065,26,1,-9)


def place(path, kind, source, handle):
    # The broad side of the bottle lies across the short jaw axis.
    z, yaw = {'cube':(.28,24), 'lego':(.271,24), 'bottle':(.378,24)}[kind]
    high = .59 if kind=='bottle' else .54
    target = handle - .125*ALONG
    path.move('approach', source, .49, 48, 0, yaw)
    path.move('descend',source,z,33,0,yaw)
    path.hold('close',13,1)
    path.move('lift',source,high,44,1,yaw)
    path.move('transfer',target,high,47,1,-9)
    path.move('lower',target,z+.164,26,1,-9)
    path.hold('release',12,0)
    path.move('retreat',target,.566,25,0,-9)
    if kind!='bottle':
        shut(path,handle,False)


def plan(prompt, images):
    kind = PROMPTS.get(' '.join(str(prompt).lower().split()).rstrip('.!?'))
    if kind is None:
        raise ValueError('Unsupported instruction')
    pair, swapped = order(images)
    path = Trajectory()
    info = dict(kind=kind,swapped=swapped)
    def locate(name):
        xy, confidence = localize(pair,name)
        info[name] = dict(xy=xy.tolist(),confidence=confidence)
        return xy
    if kind=='top':
        shut(path,locate('top'),True)
    elif kind in ('cube','lego','bottle'):
        place(path,kind,locate(kind),locate('middle'))
    else:
        raise ValueError('Unknown motion')
    path.hold('settle',24,path.steps[-1][-1])
    return info,path.steps
