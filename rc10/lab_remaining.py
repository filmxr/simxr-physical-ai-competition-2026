"""Install explicitly after the RC7 standard_router allowlist. No evaluator dependencies."""
PROMPTS = {
    "spoon_sequence": "put the spoon in the cup, then put the spoon on the table",
    "middle_cube": "put the cube in the drawer and close the drawer",
    "middle_tool": "put the screwdriver in the drawer and close it",
    "middle_fork": "put the fork inside the open drawer",
    "clear_cube": "pick a rubik's cube from the storage box and put it on the table",
    "clear_bottle": "pick up the bottle from the box and put it on the table",
    "bowl": "put the blocks in the bowl",
    "unstack_boxes": "unstack the boxes on the table",
}


def install(enabled):
    import policy
    import lab_repair
    enabled = frozenset(enabled)
    if not enabled <= PROMPTS.keys() or enabled & lab_repair.MOLMO_SKILLS:
        raise ValueError("unknown or already active lab route")
    for route in enabled:
        if policy.ROUTES.get(PROMPTS[route], route) != route:
            raise ValueError("prompt conflict")
    previous = lab_repair.previous_program

    def transfers(op,skill,settings):
        if skill not in enabled:
            return (yield from previous(op,skill,settings))
        import cv2
        import numpy as np
        from lab_remaining_vision import ordered
        from lab_remaining_motion import fill_bowl
        try:
            views = ordered(op)
            if skill == "bowl":
                return (yield from fill_bowl(op,views))
            if skill in {"clear_cube","clear_bottle"}:
                from lab_remaining_motion import extract
                return (yield from extract(op,views,skill=="clear_bottle"))
            if skill.startswith("middle_"):
                from lab_remaining_motion import middle
                return (yield from middle(op,views,skill))
            if skill=="spoon_sequence":
                from lab_remaining_motion import spoon_sequence
                return (yield from spoon_sequence(op,views))
            raise ValueError("unhandled route")
        except (ValueError, ArithmeticError, cv2.error, np.linalg.LinAlgError) as error:
            op.request_flux = True
            return {"phase":str(error)}

    lab_repair.previous_program = transfers
    # RC7 already calls lab_box_geometry.unstack through its calibrated room gate.
    for route in enabled:
        policy.ROUTES[PROMPTS[route]] = route
        if route not in policy.CALIBRATION:
            policy.CALIBRATION[route] = policy.CALIBRATION["marker_beside"]
    lab_repair.MOLMO_SKILLS = lab_repair.MOLMO_SKILLS.union(enabled)
