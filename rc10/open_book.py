"""Opt-in open-book motion. Requires the pinned paired controller and arm IK."""
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from robolab_lab_rc8pairs import HOME_Q, LOWER, UPPER
from robolab_lab_rc8pairs.robolab_lab_drawer import controller as prior, thumbnail
try:
    from pose_ik import panda_flange
except ImportError:
    from positronic.simulator.robolab.pose_ik import panda_flange

AXES = Rotation.from_euler('z', 49., degrees=True).as_matrix()
PAD = np.array([-.042, 0., .150, 1.])
TEXT = prior.PROMPT.lower()
REST = ('_standard', '_native_route', '_lab_operator', '_drawer_session',
        '_review_instruction', '_expanded_prompt', '_rc8pairs_session', '_book_session',
        '_drawer_pack_session', '_cup_blue', '_more_skill', '_box_stack', '_rc8marker_session')


def normalize(text):
    return ' '.join(text.lower().split()).rstrip('.!?') if isinstance(text, str) else ''


def laboratory(images):
    """Retain the room, hand, table, cover, stereo and ambiguity gates."""
    pair, swapped = prior.order(images)
    center, confidence = prior.localize(pair, 'book')
    # Resolve fractional-pixel shifts only around the two approved peaks.
    delta = []
    for side, (im, (x, y, right, bottom)) in enumerate(zip(pair, prior.PATCHES['book'])):
        sample = prior.references()['book'+str(side)]
        score = cv2.matchTemplate(im[y-20:bottom+20, x-22:right+22], sample,
                                  cv2.TM_CCOEFF_NORMED)
        _, _, _, (u, v) = cv2.minMaxLoc(score)
        if not (0 < u < score.shape[1]-1 and 0 < v < score.shape[0]-1):
            raise ValueError('Cover at search boundary')
        def vertex(line):
            l, m, r = map(float, line)
            return .5*(l-r)/min(l+r-2*m, -1e-6)
        delta.extend([u-22+vertex(score[v, u-1:u+2]), v-20+vertex(score[v-1:v+2, u])])
    jac = prior.references()['book_jac']
    shift = np.linalg.lstsq(jac, delta, rcond=None)[0]
    refined = np.asarray(prior.CALIBRATION['book'][:2])+shift
    if (np.linalg.norm(jac@shift-delta) > 1.35 or np.linalg.norm(refined-center) > .003
            or np.linalg.norm(shift) > .032):
        raise ValueError('Inconsistent cover projections')
    return swapped, refined, confidence


def check_wrist(image):
    # At open home the blue cover exits the top of the wrist field.
    rgb = prior.decode(image)
    mask = prior.blue(rgb)
    stats = cv2.connectedComponentsWithStats(mask)[2][1:]
    large = stats[stats[:, 4] > 1700]
    if len(large) != 1:
        raise ValueError('Ambiguous wrist')
    x, y, w, h, area = large[0]
    if not (92 < x < 198 and y <= 2 and 99 < w < 170 and 63 < h < 187
            and .47 < area/(w*h) < .86):
        raise ValueError('No matching cover at home')
    # A cover inside a pale box can have almost the same silhouette.
    # The left wall is shaded and a sloping rim crosses below the cover.
    # Compare these areas to the clear surface to the right in this frame.
    left = rgb[8:125, 52:97].astype(float)
    below = rgb[146:184, 133:278].astype(float)
    right = rgb[20:125, 286:365].astype(float)
    if (below.std() > 6 or abs(left.mean()-right.mean()) > 14
            or np.ptp(left.mean((0,1))-right.mean((0,1))) > 10):
        raise ValueError('Obstructed tabletop around cover')


def blade(image, anchor=None):
    """Robust upper edge from blue support in the ordered near view."""
    mask = prior.blue(prior.decode(image))
    mask[:84] = 0
    if anchor is not None:
        x, y, width = anchor
        mask[:, :max(0, x-width//2)] = 0
        mask[:, x+width+width//2:] = 0
        mask[:max(0, y-width)] = 0
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    candidates = []
    for i, (x, y, width, height, area) in enumerate(stats[1:], 1):
        if width < 42 or area < 1200 or height < 19:
            continue
        if anchor is not None:
            x0, _, w0 = anchor
            if (not .5*w0 < width < 1.55*w0
                    or abs(x+width/2-x0-w0/2) > .48*w0):
                continue
        rows = (labels[y:y+height, x:x+width] == i).sum(axis=1)
        supported = np.flatnonzero(rows >= width*.24)
        if len(supported) > 12:
            candidates.append((int(x), int(y+supported[0]), int(width)))
    if len(candidates) != 1:
        if anchor is not None:
            return None  # Freeze the last correction under occlusion.
        raise ValueError('Ambiguous near silhouette')
    return candidates[0]


def hinge(center):
    return np.r_[center, .120] - .074*AXES[:, 0]


def trajectory(center):
    path = prior.Trajectory()
    prior.open_cover(path, center)
    path.hold('settle', 24, 0.)
    return path.steps


class Session:
    def __init__(self, prompt, pair, timing, tool, joint_row, *, locate=laboratory):
        if normalize(prompt) != TEXT:
            raise ValueError('Foreign prompt')
        swapped, self.center, confidence = locate(pair)
        self.near = int(not swapped)
        self.anchor = thumbnail(pair)
        self.edge = blade(pair[self.near])
        self.timing, self.tool, self.joint_row = timing, tool, joint_row
        self.path = trajectory(self.center)
        self.chunks = iter(timing._chunks(self.path))
        self.info = dict(swapped=bool(swapped), xy=self.center.tolist(),
                         confidence=list(map(float, confidence)), edge=self.edge, feedback=[])
        self.sent = self.angle = 0
        self.inset = 0.
        self.last = None

    def correct(self, image, chunk):
        # Keep the low pad and fixed wrist of the paired scoop until
        # the backing has room below the lid. Move toward the hinge only
        # after seeing the cover rise. Freeze the inset if the rim vanishes.
        edge = blade(image, self.edge)
        goal = self.inset
        pad = (panda_flange(self.q) @ self.tool @ PAD)[:3]
        planar = (AXES.T @ (pad-hinge(self.center)))[[0,2]]
        radius = float(np.linalg.norm(planar))
        rise = None if edge is None else (self.edge[1]-edge[1])/self.edge[2]
        if rise is not None and self.angle >= 54:
            progress = np.clip((rise-.10)/.12, 0., 1.)
            outward = np.clip((radius-.143)/.005, 0., 1.)
            # Extra purchase near the rim, capped at 5 mm per reply.
            target = progress*(.007+.003*outward)
            goal = float(np.clip(target, self.inset, self.inset+.005))
        self.info['feedback'].append(dict(at=self.angle, rise=rise, radius=radius, inset=goal))
        updated = []
        for j, (phase, xyz, turn, grip) in enumerate(chunk, 1):
            u = j/len(chunk)
            inset = self.inset+(goal-self.inset)*u*u*(3-2*u)
            nominal = xyz+turn@PAD[:3]-hinge(self.center)
            offset = -inset*nominal/np.linalg.norm(nominal)
            updated.append((phase, xyz+offset, turn, grip))
            self.offset = offset
        self.angle += len(chunk)
        self.inset = goal
        return updated

    def advance(self, prompt, pair, joints):
        self.q = np.asarray(joints, dtype=float).reshape(7)
        small = thumbnail(pair)
        diff = np.minimum(abs(small[:,None]-self.anchor),40).mean(axis=(2,3,4))
        if (normalize(prompt) != TEXT or not np.isfinite(self.q).all()
                or np.any(self.q < LOWER-.005) or np.any(self.q > UPPER+.005)
                or np.max(diff.diagonal()) > 17
                or np.min(np.fliplr(diff).diagonal()-diff.diagonal()) < 6):
            raise ValueError('Changed observation or invalid joints')
        if not self.sent and np.max(abs(self.q-HOME_Q)) > .035:
            raise ValueError('Arm away from home')
        chunk = next(self.chunks, None)
        if chunk is None:
            return np.repeat(self.last, self.timing.MAX_ROWS, axis=0)
        if chunk[0][0] == 'turn':
            chunk = self.correct(pair[self.near], chunk)
        if chunk[0][0] == 'free' and self.inset:
            # Ease the correction out continuously over both withdrawal replies.
            start = self.sent - next(i for i,s in enumerate(self.path) if s[0]=='free')
            n = sum(s[0]=='free' for s in self.path)
            def release(j):
                u = (start+j)/n
                return 1-u*u*(3-2*u)
            chunk = [(phase, xyz+self.offset*release(j), rot, grip)
                     for j,(phase,xyz,rot,grip) in enumerate(chunk,1)]
        batch = next(self.timing.cube_steps(self, chunk, self.tool, prior.DOWN, self.joint_row))
        if (batch.shape != (len(chunk),8) or batch.dtype != np.float32
                or not np.isfinite(batch).all() or np.any(batch[:,7]!=0.)
                or np.any(batch[:,:7] < LOWER) or np.any(batch[:,:7] > UPPER)):
            raise ValueError('Invalid open-book action')
        self.sent += len(batch)
        self.last = batch[-1:].copy()
        return batch


def bind(router, *, enabled=False):
    """Wrap the pinned router once, only when explicitly enabled."""
    previous, k = router.infer, router.keys
    if not enabled:
        return previous

    def infer(owner, obs):
        session = getattr(owner, '_cover_motion', None)
        prompt = obs.get(k.PROMPT)
        if session is None and normalize(prompt) != TEXT:
            return previous(owner, obs)
        try:
            if getattr(owner, '_lab_fallback', False):
                raise ValueError('Retired')
            q, g = (np.asarray(obs[key]) for key in (k.JOINT_POSITION, k.GRIPPER_POSITION))
            if (q.dtype.kind not in 'iuf' or q.shape not in ((7,), (1,7))
                    or g.dtype.kind not in 'iuf' or g.size != 1 or not -.05 <= g.item() <= .12):
                raise ValueError('Invalid robot packet')
            pair = (obs[k.EXTERIOR], obs[k.EXTERIOR_2])
            if all(isinstance(im,np.ndarray) for im in pair) and pair[0].shape != pair[1].shape:
                raise ValueError('Resolution mismatch')
            if session is None:
                if (getattr(owner, '_queries', 0) or g.item() > .05
                        or any(getattr(owner, field, None) is not None for field in REST)):
                    raise ValueError('Existing session')
                check_wrist(obs[k.WRIST])
                session = Session(prompt, pair, router.timing_desk, router.CUBE_TOOL, router.joint_row)
            elif k.WRIST in obs:
                prior.decode(obs[k.WRIST])
            rows = session.advance(prompt, pair, q)
        except (ValueError, KeyError, TypeError, IndexError, ArithmeticError, cv2.error, np.linalg.LinAlgError):
            # Do not let the older open-book handler retry an ambiguous start.
            owner._lab_fallback = True
            return router.policy.original_infer(owner, obs)
        owner._cover_motion = session
        owner._queries = getattr(owner,'_queries',0)+1
        return {k.ACTION: rows}

    return infer
