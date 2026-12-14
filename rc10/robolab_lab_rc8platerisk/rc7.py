"""Optional RC7 inference wrapper. The caller chooses supported instructions."""
import cv2
import numpy as np

from . import Session, ROUTES


def _key(prompt):
    return ' '.join(prompt.lower().split()).rstrip('.!?') if isinstance(prompt, str) else ''


def bind(router, enabled=()):
    """Return a function with standard_router.infer's calling convention.

    Never claim an episode partway through. Preserve RC7 routing on initial
    rejection. After accepting an episode, send any refusal to the base policy.
    """
    allowed = frozenset(enabled)
    if allowed.difference(ROUTES):
        raise ValueError('Unknown laboratory instruction')
    if not allowed:
        return router.infer
    prompts = {_key(p): p for p in allowed}
    keys, previous = router.keys, router.infer

    def infer(owner, observation):
        if getattr(owner, '_plate_declined', False):
            return router.policy.original_infer(owner, observation)
        current = getattr(owner, '_plate_reserve', None)
        instruction = prompts.get(_key(observation.get(keys.PROMPT)))
        if current is None:
            if (instruction is None or getattr(owner, '_queries', 0) != 0
                    or getattr(owner, '_lab_fallback', False)
                    or getattr(owner, '_plate_reserve_skipped', False)
                    or getattr(owner, '_standard', None) is not None
                    or getattr(owner, '_lab_operator', None) is not None):
                owner._plate_reserve_skipped = True
                return previous(owner, observation)
            session = Session()
        else:
            session = current
        try:
            views = [observation[keys.EXTERIOR], observation[keys.EXTERIOR_2]]
            actions = session.advance(instruction, views, observation[keys.JOINT_POSITION])
            if (actions.ndim != 2 or actions.shape[1] != 8 or not 1 <= len(actions) <= 18
                    or actions.dtype != np.float32 or not np.isfinite(actions).all()):
                raise ValueError('Invalid laboratory reply')
        except (KeyError, TypeError, ValueError, ArithmeticError, cv2.error, np.linalg.LinAlgError):
            if current is None:
                owner._plate_reserve_skipped = True
                return previous(owner, observation)
            owner._plate_declined = True
            return router.policy.original_infer(owner, observation)
        owner._plate_reserve = session
        owner._queries = getattr(owner, '_queries', 0) + 1
        return {keys.ACTION: actions}
    return infer
