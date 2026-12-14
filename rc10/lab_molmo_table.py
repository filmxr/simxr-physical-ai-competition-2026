"""Opt-in extension. Call install after standard_router applies its lab allowlist."""
from lab_molmo_vision import camera_pair_from_operator
from lab_molmo_book import transfer

PROMPTS = {
    "bottle_book": "put the bottle on top of the book",
    "pen_book": "remove the pen from the cup and put the pen on the book",
    "plate_turn": "flip over the plate",
}


def install(enabled):
    import policy
    import lab_repair

    enabled = frozenset(enabled)
    if not enabled <= PROMPTS.keys():
        raise ValueError("unknown tabletop route")
    if any(PROMPTS[k] in policy.ROUTES or k in policy.CALIBRATION for k in enabled):
        raise ValueError("existing lab route would be overwritten")
    previous = lab_repair.previous_program

    def tabletop(op, skill, settings):
        if skill not in enabled:
            return (yield from previous(op, skill, settings))
        try:
            views = camera_pair_from_operator(op)
            if skill == "plate_turn":
                from lab_molmo_plate import turn_plate
                return (yield from turn_plate(op, views))
            return (yield from transfer(op, views, skill == "bottle_book"))
        except (ValueError, ArithmeticError) as error:
            op.request_flux = True
            return {"phase": str(error)}

    for name in enabled:
        policy.ROUTES[PROMPTS[name]] = name
        policy.CALIBRATION[name] = policy.CALIBRATION["marker_beside"]
    lab_repair.previous_program = tabletop
    lab_repair.MOLMO_SKILLS = lab_repair.MOLMO_SKILLS.union(enabled)
