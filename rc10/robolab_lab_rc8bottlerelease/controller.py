"""Neck carry and camera-guided pivot in the 155 mm flange-tip frame."""
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from . import vision

BOTTLE = 'Put the bottle on the table'
ROUTES = {BOTTLE: vision.bottle}
DOWN = np.diag([1., -1., -1.])
HOME = np.array([.493, -.0566, .575])
HOME_ROT = Rotation.from_quat([-.99099, .0867, -.1002, -.01957]).as_matrix()
NOMINAL_REACH = .264
REACH_STEP = .001  # Spacing of the axial search in vision.held_rim.


def trajectory(stages):
    last, rot = HOME, HOME_ROT
    for phase, xy, z, yaw, grip, n in stages:
        target = np.r_[xy, z]
        turn = Rotation.from_euler('z', yaw, degrees=True).as_matrix() @ DOWN
        interp = Slerp([0, 1], Rotation.from_matrix([rot, turn]))
        t = np.arange(1, n+1, dtype=float)/n
        t = t*t*(3-2*t)
        for u, r in zip(t, interp(t).as_matrix()):
            yield phase, last+(target-last)*u, r, grip
        last, rot = target, turn


def plan(prompt, views):
    if not isinstance(prompt, str) or prompt != BOTTLE:
        raise ValueError('Unsupported instruction')
    pair, swap = vision.ordered(views)
    xy, yaw = vision.bottle(pair)
    if not (.46 < xy[0] < .53 and -.222 < xy[1] < -.155):
        raise ValueError('Target outside calibrated working area')

    # Offset from the neck towards the cap to clear the shoulder. The
    # heavy end can swing down to ~275 mm below the pads during lift.
    axis = np.array([np.cos(np.deg2rad(yaw)), np.sin(np.deg2rad(yaw))])
    pick = xy + .015*axis
    # Turn in the air so the barrel lies parallel to the long stroke.
    # Extend along the barrel as its base takes weight. This gives
    # the neck room to pivot without a crosswise push at touchdown.
    # The barrel trailed the pad axis by about 2.4 degrees after pivot.
    # Apply the correction during free flight and rotate the entire
    # set-down stroke with it, avoiding a twist against the tabletop.
    heading = 2.4
    along = np.array([np.cos(np.deg2rad(heading)), np.sin(np.deg2rad(heading))])
    # Both previous X-aligned landings converged near +71 mm in Y
    # after substantial free roll. Place directly in that region.
    goal = np.array([.56, .0715])
    landing = goal - .109*along
    # The tip lies about 5–6 mm above the neck centre after pivot.
    # Approach the last centimetre separately, unload on the barrel and
    # let the arm stop before opening. Avoid pressing the neck into the table.
    rest = vision.TABLE + .045 + .0055
    stages = [
        ('align', pick, .333, yaw, 0, 45),
        ('descend', pick, .158, yaw, 0, 29),
        ('seat', pick, .158, yaw, 0, 6),
        ('close', pick, .158, yaw, 1, 13),
        ('lift', pick, .466, yaw, 1, 56),
        ('transfer', landing, .466, heading, 1, 72),
        ('approach', landing, .370, heading, 1, 26),
        ('pivot', landing+.080*along, .269, heading, 1, 34),
        ('lower', goal, .173, heading, 1, 31),
        ('land', goal, rest, heading, 1, 22),
        ('unload', goal, rest, heading, 1, 16),
        ('trim', goal, rest, heading, 1, 14),
        ('quiet', goal, rest, heading, 1, 14),
        ('release', goal, rest, heading, 0, 12),
        ('retreat', goal, .337, heading, 0, 26),
        ('settle', goal, .337, heading, 0, 92),
    ]
    return dict(swapped=swap, center=xy.tolist(), yaw=float(yaw)), trajectory(stages)


def landing_dz(span):
    """Only compensate for neck slip resolved beyond two rim search steps."""
    error = NOMINAL_REACH - span
    # Compare bin counts so floating-point drift at ±2 mm cannot trigger motion.
    if round(abs(error) / REACH_STEP) <= 2:
        return 0.
    return np.clip(1.4*error, -.001, .008)


def align_held(steps, start, pair, joints):
    """Update only pending poses. No motion towards the object after opening."""
    try:
        from pose_ik import panda_flange
    except ImportError:
        from positronic.simulator.robolab.pose_ik import panda_flange
    tip = (panda_flange(joints) @ [0.,0.,.155,1.])[:3]
    landing = steps[start][0]=='land'
    previous = steps[start-1][1]
    try:
        yaw, span = vision.held_rim(pair,tip)
    except ValueError:
        yaw, span = None, NOMINAL_REACH
    # With the base rim supporting the load, move the neck on its arc.
    # After the second rim lands, keep the pinch nearly fixed and trim
    # by turning the pads. Allow the wrist to settle while still closed.
    # Avoid injecting a turn for subpixel differences, and keep the
    # wrist near the intended lateral position during the pivot.
    limit = 3. if landing else 1.6
    turn = 0. if yaw is None or abs(yaw)<.35 else np.clip(-yaw, -limit, limit)
    radius = min(span, .003/max(1e-6,abs(np.deg2rad(turn)))) if landing else .034
    if landing:
        # A shorter measured reach means that the neck has slipped down
        # through the pads as it tilted. Leave space for that offset.
        dz = landing_dz(span) if yaw is not None else 0.
        count = 22
    else:
        # Unexpected upward tracking error under sustained load suggests
        # pressure on the near rim. Relieve it before opening the jaws.
        dz = np.clip(1.65*(tip[2]-previous[2]-.0012), 0., .006)
        count = 14
    for i, (phase, xyz, rotation, _) in enumerate(steps[start:]):
        w = min((i+1)/count,1.)
        w = w*w*(3.-2.*w)
        angle = np.deg2rad(turn*w)
        xyz[:2] += radius*np.array([1.-np.cos(angle),np.sin(angle)])
        if phase not in ('retreat','settle'):
            xyz[2] += dz*w
        elif phase=='retreat':
            xyz[2] += dz*(.337-xyz[2])/(.337-previous[2])
        rotation[:] = Rotation.from_euler('z',angle).as_matrix() @ rotation
    return dict(phase=steps[start][0],yaw_deg=yaw,turn_deg=turn,span_m=span,dz_m=dz)
