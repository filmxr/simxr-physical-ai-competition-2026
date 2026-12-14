"""Opt-in MolmoSpaces extensions. No registration on import."""
from .common import ordered

PROMPTS = {
    'pan_bridge': 'remove the lid from the pan',
    'bin_left': 'move the box to the left',
    'pen_bowl': 'put the pen in the bowl',
}
# The public entry point only accepts physically qualified routes.
QUALIFIED = frozenset({'pan_bridge', 'bin_left'})


def install(routes=()):
    routes = frozenset(routes)
    if routes - QUALIFIED:
        raise ValueError('unqualified tabletop route')
    if routes:
        _register(routes)


def _register(routes):
    """Also used before qualification by the isolated physical test harness."""
    import policy
    import lab_repair
    import cv2
    from .lid.controller import take_off
    from .box.controller import translate

    programs = dict(pan_bridge=take_off, bin_left=translate)
    if 'pen_bowl' in routes:  # Bench only. This module is excluded from the archive.
        from .pen.controller import insert
        programs['pen_bowl'] = insert
    if any(PROMPTS[k] in policy.ROUTES or k in policy.CALIBRATION for k in routes):
        raise ValueError('duplicate route')
    previous = lab_repair.previous_program

    def tabletop(op, skill, settings):
        if skill not in routes:
            return (yield from previous(op, skill, settings))
        try:
            yield from programs[skill](op, ordered(op))
            return {'phase': 'released'}
        except (ValueError, ArithmeticError, cv2.error) as error:
            op.request_flux = True
            return {'phase': str(error)}

    for k in routes:
        policy.ROUTES[PROMPTS[k]] = k
        policy.CALIBRATION[k] = policy.CALIBRATION['marker_beside']
    lab_repair.previous_program = tabletop
    lab_repair.MOLMO_SKILLS = lab_repair.MOLMO_SKILLS.union(routes)
