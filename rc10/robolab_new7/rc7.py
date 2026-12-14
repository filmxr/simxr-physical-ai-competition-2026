"""Optional RC7 wrapper. No dispatch change on import, no routes on by default."""
import cv2
import numpy as np

from . import Session
from .controller import MARKER, PEN, DRAWER

# Only motions with two passing native analogue layouts are eligible for opt-in.
CONFIRMED = frozenset((MARKER, PEN))
RECOVERABLE = (ValueError, KeyError, TypeError, ArithmeticError, cv2.error, np.linalg.LinAlgError)


def normalize(text):
    return ' '.join(text.lower().split()).rstrip('.!?') if isinstance(text, str) else ''


def bind(router, *, enabled=()):
    """Return a replacement for standard_router.infer. Call before server.main()."""
    allowed = frozenset(enabled)
    if not allowed <= CONFIRMED:
        raise ValueError('Unknown or unverified laboratory instruction')
    previous = router.infer
    if not allowed:
        return previous
    keys = router.keys
    prompts = {normalize(p): p for p in allowed}

    def infer(owner, observation):
        if getattr(owner, '_lab_fallback', False):
            return router.policy.original_infer(owner, observation)
        if getattr(owner, '_new7_skipped', False):
            return previous(owner, observation)

        prompt = prompts.get(normalize(observation.get(keys.PROMPT)))
        session = getattr(owner, '_new7_session', None)
        first = session is None
        if first:
            if (prompt is None or getattr(owner, '_queries', 0) != 0
                    or getattr(owner, '_standard', None) is not None
                    or getattr(owner, '_lab_operator', None) is not None):
                owner._new7_skipped = True
                return previous(owner, observation)
            session = Session()
        try:
            pair = (observation[keys.EXTERIOR], observation[keys.EXTERIOR_2])
            actions = session.advance(prompt, pair, observation[keys.JOINT_POSITION])
            if (actions.ndim != 2 or actions.shape[1] != 8 or not 1 <= len(actions) <= 18
                    or actions.dtype != np.float32 or not np.isfinite(actions).all()):
                raise ValueError('Invalid laboratory reply')
        except RECOVERABLE:
            if first:
                owner._new7_skipped = True
                return previous(owner, observation)
            owner._lab_fallback = True
            return router.policy.original_infer(owner, observation)
        owner._new7_session = session
        owner._queries = getattr(owner, '_queries', 0) + 1
        return {keys.ACTION: actions}

    return infer
