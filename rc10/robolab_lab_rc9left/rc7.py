"""Optional per-session adapter for the existing RC7 server.

Use start() once, before parent dispatch. None is a refusal without motion.
The caller explicitly chooses which prompts have enough evidence to enable.
This module registers no handlers and never reads episode metadata.
"""
from . import ROUTES, Session


def normalize(text):
    return ' '.join(text.lower().split()).rstrip('.!?') if isinstance(text,str) else ''


def start(observation, *, enabled=(), keys=None):
    """Return (bound_session, first_reply) or None before any command."""
    if keys is None:
        from flux3_serving import keys
    wanted=normalize(observation.get(keys.PROMPT))
    prompt=next((p for p in ROUTES if p in enabled and normalize(p)==wanted),None)
    if prompt is None:
        return None
    candidate=BoundSession(prompt,keys)
    try:
        return candidate,candidate.infer(observation)
    except (ValueError,TypeError,KeyError):
        return None


class BoundSession:
    """If a later observation fails, propagate the error and permanently retire the plan."""
    def __init__(self,prompt,keys):
        self.keys=keys
        self.prompt=prompt
        self.session=Session()

    def infer(self,observation):
        k=self.keys
        try:
            if normalize(observation.get(k.PROMPT))!=normalize(self.prompt):
                raise ValueError('Instruction changed')
            packet=[observation[k.EXTERIOR],observation[k.EXTERIOR_2]]
            rows=self.session.advance(self.prompt,packet,observation[k.JOINT_POSITION])
            return {k.ACTION:rows}
        except (ValueError,KeyError,TypeError):
            self.session.failed=True
            raise
