"""Opt-in screwdriver overlay for molmo_rc8pairs.

The frozen controller retains its original experiment note for hash identity.
See the overlay's RESULTS.md for the two native runs.
"""
from .candidate_tool import PROMPTS
from .candidate_tool import install as _install


def install(routes=()):
    """Register once after the RC7-compatible MolmoSpaces allowlist."""
    selected = frozenset(routes)
    if not selected:
        return
    if selected != PROMPTS.keys():
        raise ValueError("unknown screwdriver overlay route")
    import policy
    for text, route in policy.ROUTES.items():
        if route in selected and text != PROMPTS[route]:
            raise ValueError("tool route has another prompt")
    _install(selected)
