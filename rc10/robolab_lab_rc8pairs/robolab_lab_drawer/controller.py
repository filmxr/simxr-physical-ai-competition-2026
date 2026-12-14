"""One-shot shoulder RGB tabletop planner. All endpoints are native DROID eef_frame targets."""
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

PROMPT = "Open the book"
PATCHES = {"book": ((366, 217, 464, 271), (331, 298, 464, 355))}
CALIBRATION = {"book": (.43, -.27, .13)}
DOWN = np.array([[0., -1., 0.], [-1., 0., 0.], [0., 0., -1.]])
HOME = np.array([.466, -.049, .709])
HOME_TURN = Rotation.from_matrix([[.9649, -.1758, .1952], [-.1679, -.9842, -.0562],
                                  [.202, .0214, -.9792]]).as_matrix() @ Rotation.from_euler('z',90,degrees=True).as_matrix()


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
    # Keep the original fixed room crops and their original weighting.
    return cv2.resize(np.concatenate([rgb[0:240, :120],np.tile(rgb[:60,520:],(4,1,1))],axis=1),
                      (24,24),interpolation=cv2.INTER_AREA).astype(float)


def room_errors(pair):
    """Score both hypotheses for each independently ordered shoulder."""
    room = references()['room']
    delta = np.stack([background(im) for im in pair])[:, None] - room
    raw = np.abs(delta).mean(axis=(2, 3, 4))
    # Permit only the brightness change shared by both views and all RGB
    # channels. Opposing signs give zero. Never fit a gain or per-view bias.
    shifts = np.median(delta[[0, 1], [0, 1]], axis=(1, 2))
    bias = np.clip(shifts.min(), 0, 12) + np.clip(shifts.max(), -12, 0)
    residual = np.abs(delta - bias).mean(axis=(2, 3, 4))
    return raw, bias, residual


def check_table(pair):
    """Compare corresponding clear tabletop patches away from the cover."""
    from ..vision import TABLE, project
    for x in (.45, .55, .65):
        for y in (0., .1, .2):
            pixels = np.rint(project(np.array([x, y, TABLE]))).astype(int)
            colors = [np.median(im[v-6:v+7, u-6:u+7], axis=(0, 1))
                      for im, (u, v) in zip(pair, pixels)]
            if np.max(np.abs(colors[0] - colors[1])) > 12:
                raise ValueError('Inconsistent tabletop lighting or obstruction')


def order(images):
    # The existing home-gripper projections, wall, table and window checks
    # are independent of the peripheral room crops and the book itself.
    from ..vision import camera
    pair = tuple(decode(v) for v in images)
    if len(pair) != 2:
        raise ValueError("Need exactly two views")
    sides = tuple(map(camera, pair))
    if sides[0] == sides[1]:
        raise ValueError('Duplicated shoulder')
    if sides[0]:
        pair = pair[::-1]
    raw, _, residual = room_errors(pair)
    for scores in (raw, residual):
        if np.any(scores[:, ::-1].diagonal() - scores.diagonal() < 23):
            raise ValueError('Ambiguous or contradictory shoulders')
    if residual.diagonal().max() > 12:
        raise ValueError('Wrong room')
    check_table(pair)
    return pair, bool(sides[0])


def blue(rgb):
    return cv2.inRange(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV), (100, 70, 45), (140, 255, 255))


def check_cover(image, sample, x, y):
    # Search the whole work surface for a competing cover, even outside
    # the small stereo search window. The near cover can run off the bottom.
    mask = blue(image)
    mask[:150] = 0
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    expected = blue(sample) != 0
    area = expected.sum()
    large = np.flatnonzero(stats[1:, cv2.CC_STAT_AREA] >= area / 4) + 1
    if len(large) != 1:
        raise ValueError('Missing or ambiguous blue cover')
    h, w = expected.shape
    overlap = labels[y:y+h, x:x+w][expected] == large[0]
    if overlap.mean() < .8:
        raise ValueError('Cover disagrees with template')


def localize(pair, key):
    # Apply the same independently estimated bias to the photometric veto.
    # Never fit it to the target or change the pixels used to locate the peak.
    _, bias, _ = room_errors(pair)
    delta, quality = [], []
    for side, (image, rect) in enumerate(zip(pair,PATCHES[key])):
        x,y,r,b = rect
        sample = references()[key+str(side)]
        x0,y0 = x-22,y-20
        search = image[y0:b+20,x0:r+22]
        score = cv2.matchTemplate(search,sample,cv2.TM_CCOEFF_NORMED)
        _,peak,_,(u,v) = cv2.minMaxLoc(score)
        error = np.mean(abs(search[v:v+b-y,u:u+r-x].astype(float)-sample-bias))
        # Preserve the original peak, photometric error and ambiguity vetoes.
        score[max(0,v-6):v+7,max(0,u-6):u+7] = -1
        if peak<.82 or error>20 or score.max()>.995*peak:
            raise ValueError(f'Uncertain {key} view {side}')
        check_cover(image, sample, u+x0, v+y0)
        delta.extend([u+x0-x,v+y0-y])
        quality.append(round(peak,4))
    jac = references()[key+'_jac']
    shift = np.linalg.lstsq(jac, delta, rcond=None)[0]
    # Rounding four projections to integer pixels accounts for at most
    # one pixel of Euclidean residual. Allow half a pixel for matching.
    if np.linalg.norm(jac@shift-delta)>1.5 or np.linalg.norm(shift)>.042:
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
    # Ease the cover past vertical and clear the descending edge.
    for angle in range(4,109,4):
        a=np.deg2rad(angle)
        reach('turn',-.074+.143*np.cos(a)+.002*np.sin(a),
              .12+.143*np.sin(a)-.002*np.cos(a),4)
    reach('free',-.116,.338,23)
    path.move('clear',center,.52,46,0)


def plan(prompt, images, *, bench=False):
    if not isinstance(prompt, str) or ' '.join(prompt.lower().split()).rstrip('.!?') != PROMPT.lower():
        raise ValueError('Unsupported instruction')
    if bench:
        # Only the offline replay harness supplies the archived proxy calibration.
        from .bench import observe
        swapped, observations = observe(images, 'book')
        xy, confidence = observations['book']
    else:
        pair, swapped = order(images)
        xy, confidence = localize(pair, 'book')
    path = Trajectory()
    open_cover(path, xy)
    path.hold('settle', 24, path.steps[-1][-1])
    info = dict(kind='book', swapped=swapped, book=dict(xy=xy.tolist(), confidence=confidence))
    return info, path.steps


