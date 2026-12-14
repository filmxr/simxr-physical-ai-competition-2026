"""Opt-in lab policies for the existing RC7-compatible observation router."""

PROMPTS = {
    "pen_bowl": "put the pen in the bowl",
    "middle_cube": "put the cube in the drawer and close the drawer",
    "bowl": "put the blocks in the bowl",
    "middle_fork": "put the fork inside the open drawer",
}


def install(routes=()):
    """Call after applying the lab allowlist. Empty registration is a no-op."""
    selected = frozenset(routes)
    if not selected:
        return
    if not selected <= PROMPTS.keys():
        raise ValueError("unqualified lab route")

    import cv2
    import lab_repair
    import numpy as np
    import policy
    from .vision import ordered
    from .motion import fill_bowl, middle

    if selected & lab_repair.MOLMO_SKILLS:
        raise ValueError("lab route already active")
    for route in selected:
        prompt = PROMPTS[route]
        if policy.ROUTES.get(prompt, route) != route:
            raise ValueError("prompt conflict")
        if any(name == route and text != prompt for text, name in policy.ROUTES.items()):
            raise ValueError("lab route has another prompt")
    previous = lab_repair.previous_program

    def transfers(op, skill, settings):
        if skill not in selected:
            return (yield from previous(op, skill, settings))
        try:
            views = ordered(op)
            if skill == "middle_cube":
                from .cube_close import place
                return (yield from place(op, views))
            if skill == "bowl":
                return (yield from fill_bowl(op, views))
            if skill == "pen_bowl":
                from .pen import insert
                yield from insert(op, views)
                return {"phase": "released"}
            return (yield from middle(op, views, skill))
        except (ValueError, ArithmeticError, cv2.error, np.linalg.LinAlgError) as error:
            op.request_flux = True
            return {"phase": str(error)}

    marker = policy.CALIBRATION["marker_beside"]
    for route in selected:
        policy.ROUTES[PROMPTS[route]] = route
        policy.CALIBRATION.setdefault(route, marker)
    lab_repair.previous_program = transfers
    lab_repair.MOLMO_SKILLS = lab_repair.MOLMO_SKILLS.union(selected)
