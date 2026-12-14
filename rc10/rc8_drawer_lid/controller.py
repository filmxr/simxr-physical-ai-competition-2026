"""Shoulder RGB tabletop planner. All endpoints are native DROID eef_frame targets."""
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


def order(images, *, lid=False):
    pair = tuple(decode(v) for v in images)
    if len(pair) != 2:
        raise ValueError("Need exactly two views")
    indices, corrected, offsets = [], [], []
    for image in pair:
        rooms = references()['room']
        scene = background(image)
        error = np.mean(abs(scene - rooms),axis=(1,2,3))
        side = int(np.argmin(error))
        if np.ptp(error)<23:
            raise ValueError('Wrong room or ambiguous shoulders')
        if lid:
            # Estimate an exposure offset on fixed scenery only. A single
            # scalar must explain both the room and the independent lid crop.
            residual = scene - rooms[side]
            offset = int(np.rint(np.median(residual)))
            a, b = scene - scene.mean(), rooms[side] - rooms[side].mean()
            if (error[side] > 18 or abs(offset) > 18 or
                    np.ptp(residual.mean(axis=(0,1))) > 5 or
                    (a*b).sum() <= .84*np.linalg.norm(a)*np.linalg.norm(b)):
                raise ValueError('Inconsistent room structure or lighting')
            offsets.append(offset)
            image = np.clip(image.astype(np.int16)-offset, 0, 255).astype(np.uint8)
            error = np.mean(abs(background(image)-rooms),axis=(1,2,3))
        if error[side]>12 or np.ptp(error)<23 or np.argmin(error)!=side:
            raise ValueError('Wrong room or ambiguous shoulders')
        indices.append(side)
        corrected.append(image)
    if indices[0]==indices[1]:
        raise ValueError('Duplicated shoulder')
    if lid and np.ptp(offsets)>12:
        raise ValueError('Incompatible shoulder illumination')
    pair = tuple(corrected)
    return pair[::-1] if indices[0] else pair, bool(indices[0])


def refine_peak(search, patch, u, v):
    """Refine the local 2D translation before considering the other view."""
    # The oblique rim couples u and v. Fit both using gradients from
    # both images, damping large residuals at the stationary table edge.
    def gradient(im):
        return np.stack([cv2.Sobel(im, -1, x, 1-x, scale=1/8) for x in (1, 0)], axis=-1)

    template = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY).astype(np.float32)
    image = cv2.cvtColor(search, cv2.COLOR_RGB2GRAY).astype(np.float32)
    h, w = template.shape
    center = np.array([u+(w-1)/2, v+(h-1)/2])
    fixed = gradient(template)
    shift = np.zeros(2)
    for _ in range(10):
        sample = cv2.getRectSubPix(image, (w, h), tuple(center+shift))
        residual = (sample-template).ravel()
        residual -= np.median(residual)
        grad = (.5*(fixed+gradient(sample))).reshape(-1, 2)
        weights = np.minimum(1., 12./np.maximum(abs(residual), 1.e-3))
        weighted = grad.T*weights
        step = np.linalg.solve(weighted@grad, weighted@residual)
        shift -= step
        if not np.isfinite(shift).all() or np.linalg.norm(shift) > 2:
            raise ValueError('Unstable local lid registration')
        if np.linalg.norm(step) < .01:
            break
    return shift


def lid_offsets(image, side):
    # Every band must have a unique, well-supported integer seed. Keep
    # the rim ends in view while varying the inset from the table edge.
    x, y, r, b = PATCHES['lid'][side]
    sample = references()['lid'+str(side)]
    seeds = []
    for h, w in ((round((b-y)/10), 0),
                 (round((b-y)/12), round((r-x)/40)),
                 (round((b-y)/8), round((r-x)/40))):
        patch = sample[h:b-y-h, w:r-x-w]
        search = image[y+h-20:b-h+20, x+w-22:r-w+22]
        score = cv2.matchTemplate(search, patch, cv2.TM_CCOEFF_NORMED)
        _, peak, _, (u, v) = cv2.minMaxLoc(score)
        if peak < .91 or not (0 < u < score.shape[1]-1 and 0 < v < score.shape[0]-1):
            raise ValueError('Missing lid edges')
        score[max(0,v-6):v+7,max(0,u-6):u+7] = -1
        if score.max() > .995*peak:
            raise ValueError('Ambiguous lid edges')
        seeds.append((search, patch, score, u, v, peak))

    # JPEG can interchange two diagonally adjacent local maxima. Use
    # the better supported inset as the seed only when the current
    # band itself has a near-tied maximum there on both axes.
    _, _, _, a, b, anchor = seeds[-1]
    offsets = []
    for search, patch, score, u, v, peak in seeds:
        if abs(a-u) == abs(b-v) == 1 and anchor > peak+.01:
            local = cv2.matchTemplate(search[b-1:b+patch.shape[0]+1, a-1:a+patch.shape[1]+1],
                                      patch, cv2.TM_CCOEFF_NORMED)
            if (local[1,1] > .9975*peak and local[1,1] >= .91 and
                    local[1,1] == local[:,1].max() == local[1].max()):
                if score.max() > .995*local[1,1]:
                    raise ValueError('Ambiguous lid edges')
                u, v = a, b
        delta = refine_peak(search, patch, u, v)
        offsets.append(delta + [u-22, v-20])
    return np.array(offsets)


def lid_shift(pair, jac, full_offsets):
    # In the ordered cameras each row is (du0,dv0,du1,dv1). One
    # tabletop translation must explain every band in both cameras.
    delta = np.hstack([lid_offsets(im,j) for j,im in enumerate(pair)])
    shift = np.linalg.lstsq(jac, delta.mean(axis=0), rcond=None)[0]
    projected = jac @ shift
    if (not np.isfinite(shift).all() or np.linalg.norm(shift) > .042 or
            np.max(np.linalg.norm(delta-projected, axis=1)) > 1.5):
        raise ValueError('Inconsistent lid projections')

    # The unmasked peak includes stationary edges. Use the full patch
    # for identity and check its appearance again at the fitted pose.
    # Round only when indexing pixels, never before the stereo fit.
    full = np.asarray(full_offsets, float).reshape(2,2)
    for j,(x,y,r,b) in enumerate(PATCHES['lid']):
        u,v = np.rint(projected[2*j:2*j+2]).astype(int)
        sample = references()['lid'+str(j)]
        observed = pair[j][y+v:b+v,x+u:r+u]
        h,w = round((b-y)/8), round((r-x)/20)
        def inner(im):
            return im[h:-h,w:-w]
        def border(im):
            return np.vstack((im[:h], im[-h:]))
        def score(im, region):
            return cv2.matchTemplate(region(im), region(sample), cv2.TM_CCOEFF_NORMED)[0,0]
        corr = score(observed, inner)
        if corr < .91 or np.mean(abs(observed.astype(float)-sample)) > 10:
            raise ValueError('Occluded or inconsistent lid at projected pose')
        # A conflicting full peak can be replaced only when it wins on
        # the border and loses on the lid. Keep the 3 px stereo check
        # against the common fit, including the other shoulder.
        if np.linalg.norm(full[j]-projected[2*j:2*j+2]) > 3:
            a,bias = full[j].astype(int)
            coarse = pair[j][y+bias:b+bias,x+a:r+a]
            if (corr-score(coarse, inner) < .01 or
                    score(coarse, border)-score(observed, border) < .04):
                raise ValueError('Unexplained full lid peak')
            full[j] = delta[0,2*j:2*j+2]
    if np.linalg.norm(full.ravel()-projected) > 3:
        raise ValueError('Inconsistent stereo shift')
    return shift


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
        if key == 'lid' and (peak < .91 or error > 10 or
                             not (0 < u < score.shape[1]-1 and 0 < v < score.shape[0]-1)):
            raise ValueError('Missing or inconsistent lid silhouette')
        # A target hidden by the drawer, clipped, or duplicated is unsafe.
        score[max(0,v-6):v+7,max(0,u-6):u+7] = -1
        if peak<.82 or error>(20 if key=='book' else 15) or score.max()>.995*peak:
            raise ValueError(f'Uncertain {key} view {side}')
        delta.extend([u+x0-x,v+y0-y])
        quality.append(round(peak,4))
    jac = references()[key+'_jac']
    shift = np.linalg.lstsq(jac, delta, rcond=None)[0]
    if np.linalg.norm(shift)>.042:
        raise ValueError('Inconsistent stereo shift')
    if key=='lid':
        shift = lid_shift(pair, jac, delta)
    elif np.linalg.norm(jac@shift-delta)>3:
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


def slide(path, center):
    # Put both open tips on the rear edge with the jaw line normal to
    # travel. Keep the two pads at the same depth throughout the stroke.
    yaw = 49.3
    along = Rotation.from_euler('z', yaw, degrees=True).as_matrix()[:2, 0]
    def move(phase, distance, height, ticks):
        path.move(phase, center+distance*along, height, ticks, 0, yaw)

    move('approach', -.217, .490, 74)
    move('lineup', -.217, .393, 22)
    path.hold('pause', 6, 0)
    move('slide', .112, .393, 80)

    # A reply boundary at the far rim lets the panel tip out of reach.
    # Traverse the entire unsupported interval in one 18-row reply.
    # Delay the downward component until the fingers clear the wall.
    # A loaded wrist can lag laterally by several centimetres. Keep
    # the entire crossing level, including the response wait, so the
    # trailing finger cannot hook the rim during the downstroke.
    move('cross', .242, .393, 18)
    move('follow', .286, .302, 18)
    path.hold('release_edge', 6, 0)
    move('lift_clear', .286, .415, 18)
    move('clear', .200, .474, 18)


def open_cover(path, center):
    # Book-frame X points from spine to fore-edge. The opposite finger has
    # to clear the pages while the low open pad lifts the protruding cover.
    axes=Rotation.from_euler('z',49,degrees=True).as_matrix()
    pitch=42
    tilt=axes @ Rotation.from_euler('y',pitch,degrees=True).as_matrix() @ axes.T
    turn=tilt @ down(-41)
    pad=tilt @ axes @ np.array([.042,0,-.150])
    def reach(phase, x, z, ticks):
        mount=np.r_[center,z]+axes[:,0]*x-pad
        path.move(phase,mount[:2],mount[2],ticks,0,turn)
    reach('approach',.106,.215,54)
    reach('edge',.087,.12,24)
    reach('scoop',.069,.12,15)
    path.hold('seat',6,0)
    for angle in range(5,121,5):
        a=np.deg2rad(angle)
        reach('turn',-.074+.143*np.cos(a)+.002*np.sin(a),
              .12+.143*np.sin(a)-.002*np.cos(a),3)
    reach('free',-.098,.321,21)
    path.move('clear',center,.52,46,0)


def lid_steps(center):
    path = Trajectory()
    slide(path, center)
    path.hold('settle', 24, 0)
    return path.steps


def plan(prompt, images):
    kind = PROMPTS.get(' '.join(str(prompt).lower().split()).rstrip('.!?'))
    if kind is None:
        raise ValueError('Unsupported instruction')
    pair, swapped = order(images, lid=kind=='lid')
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
    elif kind=='lid':
        return info, lid_steps(locate(kind))
    elif kind=='book':
        open_cover(path,locate(kind))
    path.hold('settle',24,path.steps[-1][-1])
    return info,path.steps
