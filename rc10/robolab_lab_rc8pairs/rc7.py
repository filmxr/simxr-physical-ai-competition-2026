"""Opt-in wrapper for RC7-style infer. Importing it changes no global dispatch."""
import cv2
import numpy as np

from . import Session, DRAWER, HOME_Q, LOWER, UPPER

BOOK = 'Open the book'
MARKER = 'Move the marker forward'
BLOCK = 'Move the yellow block forward'
CUPS = 'Unstack the cups'
PROMPTS = frozenset((DRAWER, BOOK, MARKER, BLOCK, CUPS))
RECOVERABLE = (ValueError, KeyError, TypeError, ArithmeticError, cv2.error, np.linalg.LinAlgError)


def normalize(text):
    return ' '.join(text.lower().split()).rstrip('.!?') if isinstance(text, str) else ''


def bind(router, *, enabled=()):
    """Wrap the previous inference function. Opt in with exact prompt constants."""
    allowed = frozenset(enabled)
    if not allowed <= PROMPTS:
        raise ValueError('Unknown laboratory prompt')
    previous = router.infer
    if not allowed:
        return previous

    # Keep each specialist local so a different parent revision cannot replace it.
    factories = {DRAWER: Session}
    if allowed & {MARKER, BLOCK}:
        from . import robolab_lab_move
        factories[MARKER] = factories[BLOCK] = robolab_lab_move.Session
    if CUPS in allowed:
        from . import robolab_lab_cups
        factories[CUPS] = robolab_lab_cups.Session
    if BOOK in allowed:
        from . import robolab_lab_drawer
    keys = router.keys
    prompts = {normalize(p): p for p in allowed}

    def infer(owner, observation):
        if getattr(owner, '_lab_fallback', False):
            return router.policy.original_infer(owner, observation)
        if getattr(owner, '_rc8pairs_skip', False):
            return previous(owner, observation)

        prompt = prompts.get(normalize(observation.get(keys.PROMPT)))
        session = getattr(owner, '_rc8pairs_session', None)
        first = session is None
        if first and (prompt is None or getattr(owner, '_queries', 0) != 0
                      or getattr(owner, '_standard', None) is not None
                      or getattr(owner, '_lab_operator', None) is not None):
            owner._rc8pairs_skip = True
            return previous(owner, observation)
        try:
            q = np.asarray(observation[keys.JOINT_POSITION], dtype=float).reshape(7)
            if (not np.isfinite(q).all() or np.any(q < LOWER-.005) or np.any(q > UPPER+.005)
                    or (first and np.max(np.abs(q-HOME_Q)) > .05)):
                raise ValueError('Unexpected measured arm posture')
            pair = (observation[keys.EXTERIOR], observation[keys.EXTERIOR_2])
            if first:
                if prompt == BOOK:
                    # Use only the laboratory camera calibration in deployment.
                    session = robolab_lab_drawer.Session(
                        prompt, pair, router.timing_desk, router.CUBE_TOOL, router.joint_row)
                else:
                    session = factories[prompt]()
            # One stationary request for a transiently missing rim.
            # Keep the original stereo fit and its second observation.
            if hasattr(session, 'retry_order'):
                if (prompt != CUPS or np.max(np.abs(q-HOME_Q)) > .05
                        or not -.05 <= np.asarray(observation[keys.GRIPPER_POSITION]).item() <= .05
                        or robolab_lab_cups.controller.ordered(pair)[1] != session.retry_order):
                    raise ValueError('Setup changed during reset')
                del session.retry_order
            try:
                actions = session.advance(prompt, pair, q)
            except ValueError as exc:
                if (not first or prompt != CUPS or str(exc) != 'missing stacked rims'
                        or not -.05 <= np.asarray(observation[keys.GRIPPER_POSITION]).item() <= .05):
                    raise
                # The near camera must still show both nested colors.
                cups = robolab_lab_cups.controller
                ordered, order = cups.ordered(pair)
                far, near = cups.worktop(ordered)
                if (any(cups.mask(far, color).sum() < count for color, count in
                        (('purple', 45), ('orange', 90), ('blue', 850)))
                        or cups.mask(near, 'blue').sum() < 850):
                    raise
                if any(cups.mask(near, color).sum() < 100 for color in ('orange', 'purple')):
                    raise
                session = factories[prompt]()
                session.retry_order = order
                actions = np.tile(np.r_[q, 0.].astype(np.float32), (4, 1))
            if (actions.ndim != 2 or actions.shape[1] != 8 or not 1 <= len(actions) <= 18
                    or actions.dtype != np.float32 or not np.isfinite(actions).all()):
                raise ValueError('Invalid laboratory reply')
        except RECOVERABLE:
            if first:
                owner._rc8pairs_skip = True
                return previous(owner, observation)
            owner._lab_fallback = True
            return router.policy.original_infer(owner, observation)
        owner._rc8pairs_session = session
        owner._queries = getattr(owner, '_queries', 0) + 1
        return {keys.ACTION: actions}

    return infer
