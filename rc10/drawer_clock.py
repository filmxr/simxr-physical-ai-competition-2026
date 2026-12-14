"""Opt-in open-drawer transfer for the calibrated Molmo tableware route."""
import numpy as np
from scipy.spatial.transform import Rotation

from lab_carry import trajectory, travel
from lab_remaining_motion import low_pick, move
from lab_remaining_vision import TABLE, UP, norm, strip
from lab_tableware import PROMPTS, SKILLS, locate


def _retained(op, pinch):
    if op.ik_fail_run or not .45 < op.measured_grip < .94 or abs(op.measured_grip - pinch) > .075:
        raise ValueError("unconfirmed grasp")


def _transit(op, target, rotation, pinch=None):
    """Bound each free-space segment and refit it from actual joint feedback."""
    for _ in range(6):
        pose = op.site()
        start, frame = pose[:3, 3], pose[:3, :3]
        delta = target - start
        spin = Rotation.from_matrix(rotation @ frame.T).as_rotvec()
        if norm(delta) < .012 and norm(spin) < .055:
            break
        # The first action is held for two simulator ticks. Start at rest and
        # ramp down before the next observation, including any network wait.
        span = max(norm(delta) / .12, norm(spin) / .48, 1.)
        path = [(start + t*delta, Rotation.from_rotvec(t*spin).as_matrix() @ frame)
                for t in travel(15, 3) / span]
        batch = trajectory(op, path + [path[-1]]*2)
        if batch is None:
            raise ValueError("unreachable transit")
        op.motion_started = True
        yield batch
        actual = op.site()
        if pinch is not None:
            _retained(op, pinch)
        if (norm(actual[:3, 3] - path[-1][0]) > .024
                or norm(actual[:3, :3] - path[-1][1]) > .115):
            raise ValueError("transit tracking")
    if norm(op.site()[:3, 3] - target) > .026:
        raise ValueError("transit incomplete")
    yield from move(op, target, rotation, stride=.012, limit=8)
    if pinch is not None:
        _retained(op, pinch)


def _place(op):
    # Both geometry tests must complete before even a hold can be emitted.
    views, axis, (handle, out) = locate(op, "drawer")
    source, _ = strip(views)
    center = source[:2]
    side = np.array([out[1], -out[0], 0.])
    direction = side if side @ axis > 0 else -side
    destination = handle - .108*out - .044*direction
    above = handle + .090*out + .238*UP
    down = op.down_rotation(np.cross(UP, axis))
    if (not .15 < (source-handle) @ out < .37 or abs((source-handle) @ side) > .13
            or not .90 < handle[2] < .99):
        raise ValueError("uncertain layout")
    yield from _transit(op, above, op.site()[:3, :3])
    yield from _transit(op, above, down)
    yield from _transit(op, np.r_[center, TABLE+.134], down)
    # Keep the parent's contact search, pad compensation and closure single-step.
    floor = yield from low_pick(op, center, down)
    pinch = op.measured_grip
    start = op.site()[:3, 3]
    _retained(op, pinch)
    if norm(start[:2]-center) > .007 or not .008 < start[2]-floor < .037:
        raise ValueError("uncertain lift origin")
    print("Drawer pickup", round(pinch, 4), flush=True)
    yield from move(op, np.r_[center, start[2]+.045], down, stride=.017, limit=10)
    _retained(op, pinch)
    high = np.r_[center, 1.103]
    yield from _transit(op, high, down, pinch)
    yaw = np.arctan2(np.cross(axis, direction)[2], axis @ direction)
    across = Rotation.from_rotvec(UP*yaw).as_matrix() @ down
    yield from _transit(op, high, across, pinch)
    yield from _transit(op, np.r_[destination[:2], 1.103], across, pinch)
    print("Drawer arrival", round(op.measured_grip, 4), flush=True)
    goal = np.r_[destination[:2], start[2]+(.903-floor)+.008]
    # Never unload from the high stall seen in the earlier recorded descent.
    heights = []
    for row in move(op, goal, across, stride=.012, limit=40):
        _retained(op, pinch)
        heights.append(op.site()[2, 3])
        if len(heights) >= 8 and np.ptp(heights[-8:]) < .0015:
            raise ValueError("descent stalled")
        yield row
    _retained(op, pinch)
    pose = op.site()
    if not (.90 < pose[2, 3] < .965 and pose[2, 2] < -.998 and norm(pose[:3, 3]-goal) < .004):
        raise ValueError("release pose")
    print("Drawer release", round(float(pose[2, 3]), 5), flush=True)
    for opening in np.linspace(.90, 0., 10):
        op.grip = float(opening)
        yield from op.step(goal, across)
    yield from op.wait(6, across)
    if op.measured_grip > .08 or op.ik_fail_run:
        raise ValueError("opening unconfirmed")
    yield from move(op, np.r_[destination[:2], 1.116], across, stride=.014, limit=32)
    if op.measured_grip > .08 or op.site()[2, 3] < 1.10:
        raise ValueError("withdrawal unconfirmed")
    return {"phase": "released"}


def _validate(obs, keys, policy, initial):
    q = np.asarray(obs[keys.JOINT_POSITION])
    g = np.asarray(obs[keys.GRIPPER_POSITION])
    if (q.dtype.kind not in "iuf" or q.shape not in ((7,), (1, 7)) or not np.isfinite(q).all()
            or np.any(q < policy.LOWER-.02) or np.any(q > policy.UPPER+.02)
            or g.dtype.kind not in "iuf" or g.size != 1 or not -.05 <= g.item() <= 1.05):
        raise ValueError("invalid arm observation")
    for key in (keys.EXTERIOR, keys.EXTERIOR_2, keys.WRIST):
        im = obs[key]
        if isinstance(im, bytes):
            import cv2
            im = cv2.imdecode(np.frombuffer(im, np.uint8), cv2.IMREAD_COLOR)
        if (not isinstance(im, np.ndarray) or im.dtype != np.uint8
                or im.shape not in ((360,640,3), (720,1280,3))):
            raise ValueError("invalid image")
    if initial:
        home = np.array([-.029, -.267, -.052, -1.645, -.054, 1.579, .089])
        if np.max(np.abs(q-home)) > .05 or g.item() > .08:
            raise ValueError("uncertain start")
        # Require a narrow, bright vertical pull against the dark cabinet face
        # with lit tabletop beyond it. Both recorded and native wrist mounts fit.
        wrist = policy.rgb(obs[keys.WRIST]).mean(axis=2)
        bright = wrist[25:145, 190:420] > 120
        widths = bright.sum(axis=1)
        narrow = (widths >= 4) & (widths <= 24)
        if (np.mean(wrist[12:125, 10:180]) > 100 or np.mean(wrist[10:115, 565:620]) < 160
                or narrow.sum() < 80 or np.ptp(bright[narrow].argmax(axis=1)) > 35):
            raise ValueError("wrist does not confirm drawer")


def install(router, *, enabled=False):
    """Register after the pinned camera gates. Every other skill passes through."""
    if not enabled:
        return
    text, skill = PROMPTS["drawer"], SKILLS["drawer"]
    repair, policy, keys = router.lab_repair, router.policy, router.keys
    prior, previous = repair.previous_program, router.infer
    if (getattr(prior, "_drawer_clock", False) or text in router.ROUTES
            or skill not in repair.MOLMO_SKILLS or policy.ROUTES.get(text) != skill
            or any(t != text and k == skill for t, k in policy.ROUTES.items())):
        raise ValueError("missing or ambiguous drawer binding")
    recoverable = router.RECOVERABLE + (IndexError,)

    def guarded(op):
        try:
            return (yield from _place(op))
        except recoverable as exc:
            op.request_flux = True
            return {"phase": str(exc)}

    def program(op, name, settings):
        return guarded(op) if name == skill else prior(op, name, settings)

    def infer(owner, obs):
        target = router.normalize(obs.get(keys.PROMPT, "")) == text
        bound = getattr(owner, "_tableware_prompt", None) == text
        if not target and not bound:
            return previous(owner, obs)
        if getattr(owner, "_lab_fallback", False):
            return policy.original_infer(owner, obs)
        try:
            if not target:
                raise ValueError("instruction changed")
            _validate(obs, keys, policy, not bound)
        except recoverable:
            owner._lab_fallback = True
            return policy.original_infer(owner, obs)
        return previous(owner, obs)

    program._drawer_clock = True
    repair.previous_program = program
    router.infer = infer
