"""Install only the plate command after the standard router sets its allowlist."""
from lab_molmo_plate import camera_pair_from_operator, turn_plate


def install():
    import policy
    import lab_repair

    skill_name = "plate_turn"
    prompt = "flip over the plate"
    if prompt in policy.ROUTES or skill_name in policy.CALIBRATION:
        raise ValueError("plate command already registered")
    previous = lab_repair.previous_program

    def tabletop(op, skill, settings):
        if skill != skill_name:
            return (yield from previous(op, skill, settings))
        try:
            return (yield from turn_plate(op, camera_pair_from_operator(op)))
        except (ValueError, ArithmeticError) as error:
            op.request_flux = True
            return {"phase": str(error)}

    policy.ROUTES[prompt] = skill_name
    policy.CALIBRATION[skill_name] = policy.CALIBRATION["marker_beside"]
    lab_repair.previous_program = tabletop
    lab_repair.MOLMO_SKILLS = lab_repair.MOLMO_SKILLS.union({skill_name})
