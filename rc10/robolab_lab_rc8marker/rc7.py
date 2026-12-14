"""Opt-in wrapper for RC7-style infer. Importing it changes no global dispatch."""
import cv2
import numpy as np

from . import HOME_Q, LOWER, MARKER, UPPER, Session

PROMPTS = frozenset((MARKER,))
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

    keys = router.keys
    prompts = {normalize(p): p for p in allowed}

    def infer(owner, observation):
        if getattr(owner, '_lab_fallback', False):
            return router.policy.original_infer(owner, observation)
        if getattr(owner, '_rc8marker_skip', False):
            return previous(owner, observation)

        prompt = prompts.get(normalize(observation.get(keys.PROMPT)))
        session = getattr(owner, '_rc8marker_session', None)
        first = session is None
        if first and (prompt is None or getattr(owner, '_queries', 0) != 0
                      or getattr(owner, '_standard', None) is not None
                      or getattr(owner, '_lab_operator', None) is not None):
            owner._rc8marker_skip = True
            return previous(owner, observation)
        try:
            q = np.asarray(observation[keys.JOINT_POSITION], dtype=float).reshape(7)
            if (not np.isfinite(q).all() or np.any(q < LOWER-.005) or np.any(q > UPPER+.005)
                    or (first and np.max(np.abs(q-HOME_Q)) > .05)):
                raise ValueError('Unexpected measured arm posture')
            pair = (observation[keys.EXTERIOR], observation[keys.EXTERIOR_2])
            if first:
                session = Session()
            actions = session.advance(prompt, pair, q)
            if (actions.ndim != 2 or actions.shape[1] != 8 or not 1 <= len(actions) <= 18
                    or actions.dtype != np.float32 or not np.isfinite(actions).all()):
                raise ValueError('Invalid laboratory reply')
        except RECOVERABLE:
            if first:
                owner._rc8marker_skip = True
                return previous(owner, observation)
            owner._lab_fallback = True
            return router.policy.original_infer(owner, observation)
        owner._rc8marker_session = session
        owner._queries = getattr(owner, '_queries', 0) + 1
        return {keys.ACTION: actions}

    return infer
