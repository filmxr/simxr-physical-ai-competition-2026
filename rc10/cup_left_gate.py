"""Opt-in serving adapter for a single LAB instruction. No side effects on import."""
import cv2
import numpy as np

from robolab_lab_rc9left import LOWER, UPPER, rc7, vision
from robolab_lab_rc9left.controller import CUP

INSTRUCTION = rc7.normalize(CUP)
ACTIVE = ('_standard', '_lab_operator', '_native_route', '_drawer_session',
          '_review_instruction', '_expanded_prompt', '_rc8pairs_session',
          '_drawer_pack_session', '_cup_blue', '_more_skill', '_box_stack')


def _rgb(value):
    if isinstance(value, bytes) and value:
        raw = cv2.imdecode(np.frombuffer(value, np.uint8), cv2.IMREAD_COLOR)
        if raw is not None:
            value = raw[:, :, ::-1]
    if (not isinstance(value, np.ndarray) or value.dtype != np.uint8 or
            value.shape not in ((360,640,3), (720,1280,3))):
        raise ValueError('Unrecognized camera packet')
    return value


def _packet(obs, keys, setup):
    q = np.asarray(obs[keys.JOINT_POSITION])
    grip = np.asarray(obs[keys.GRIPPER_POSITION])
    if (q.dtype.kind not in 'iuf' or q.shape not in ((7,), (1,7)) or
            not np.isfinite(q).all() or grip.dtype.kind not in 'iuf' or
            grip.size != 1 or not -.05 <= grip.item() <= (0.05 if setup else 1.05)):
        raise ValueError('Invalid arm measurement or closed starting grip')
    images = [_rgb(obs[k]) for k in (keys.EXTERIOR, keys.EXTERIOR_2)]
    if images[0].shape != images[1].shape or np.array_equal(*images):
        raise ValueError('Inconsistent shoulders')
    if keys.WRIST in obs:
        _rgb(obs[keys.WRIST])
    a, b = vision.rgb_pair(images)
    return {keys.PROMPT: obs[keys.PROMPT], keys.EXTERIOR: a, keys.EXTERIOR_2: b,
            keys.JOINT_POSITION: q}


def _check_views(pair, session, setup):
    # Tolerate occlusion during transfer. An arriving home image while
    # executing a plan is ambiguous and may be from another reset.
    ordered = pair[::-1] if session.info['swapped'] else pair
    scores = [cv2.matchTemplate(cv2.cvtColor(im[:122,300:405],cv2.COLOR_RGB2GRAY),
                                ref,cv2.TM_CCOEFF_NORMED).max()
              for im,ref in zip(ordered,vision.HOME)]
    if not setup:
        if max(scores) > .94:
            raise ValueError('Stale starting view')
        return
    if min(scores) < .94:
        raise ValueError('Unconfirmed camera pose')
    small = np.stack([cv2.resize(im,(64,36),interpolation=cv2.INTER_AREA) for im in pair])
    if np.minimum(np.abs(session.anchor-small),32).mean((1,2,3)).max() >= 4:
        raise ValueError('Shoulders changed during setup')
    # Conservative operating regions centered on the *visual* stereo fits.
    # A shoulder from another cup layout can still give a plausible 3D fit.
    xy = np.array(session.info['center'])
    if min(np.linalg.norm(xy-p) for p in ([.428,-.288], [.462,-.256])) > .006:
        raise ValueError('Outside the tested rim approach regions')


def _advance(keys, observation, bound):
    setup = bound is None or bound.session.program is None
    data = _packet(observation, keys, setup)
    if bound is None:
        selected = rc7.start(data, keys=keys, enabled=(CUP,))
        if selected is None:
            raise ValueError('No verified cup')
        bound, reply = selected
    else:
        reply = bound.infer(data)
    _check_views((data[keys.EXTERIOR], data[keys.EXTERIOR_2]), bound.session, setup)
    rows = reply[keys.ACTION]
    if (rows.dtype != np.float32 or rows.ndim != 2 or rows.shape[1] != 8 or
            not 1 <= len(rows) <= 18 or not np.isfinite(rows).all() or
            np.any(rows[:,:7] < LOWER) or np.any(rows[:,:7] > UPPER) or
            not np.isin(rows[:,7], (0.,1.)).all()):
        raise ValueError('Invalid joint command')
    return bound, reply


def install(router):
    """Call explicitly once after the existing hooks and before server binding."""
    if (getattr(router, '_cup_left_installed', False) or INSTRUCTION in router.ROUTES
            or INSTRUCTION in router.policy.ROUTES):
        raise ValueError('Conflicting cup instruction')
    previous, keys = router.infer, router.keys

    def refuse(owner, obs):
        owner._cup_left = None
        owner._lab_fallback = True
        return router.policy.original_infer(owner, obs)

    def infer(owner, obs):
        bound = getattr(owner, '_cup_left', None)
        matches = rc7.normalize(obs.get(keys.PROMPT)) == INSTRUCTION
        if bound is None and not matches:
            return previous(owner, obs)
        if not matches or getattr(owner, '_lab_fallback', False):
            return refuse(owner, obs)
        if bound is None and (getattr(owner, '_queries', 0) or
                              any(getattr(owner, name, None) is not None for name in ACTIVE)):
            return refuse(owner, obs)
        try:
            bound, reply = _advance(keys, obs, bound)
        except router.RECOVERABLE + (IndexError, StopIteration):
            return refuse(owner, obs)
        owner._cup_left = bound
        owner._queries += 1
        return reply

    router._cup_left_installed = True
    router.infer = infer
