"""One stereo-gated RoboLab session alongside the existing Molmo stack route."""
import cv2
import numpy as np

from robolab_lab_rc8move import LOWER, UPPER, rc7, vision
from robolab_lab_rc8move.controller import BOXES

HOME = np.array([-.029, -.267, -.052, -1.645, -.054, 1.579, .089])
ACTIVE = ("_standard", "_lab_operator", "_native_route", "_drawer_session",
          "_review_instruction", "_expanded_prompt", "_rc8pairs_session",
          "_drawer_pack_session", "_cup_blue", "_more_skill")


def camera(value):
    if isinstance(value, bytes) and value:
        frame = cv2.imdecode(np.frombuffer(value, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("Invalid image")
        value = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    if (not isinstance(value, np.ndarray) or value.dtype != np.uint8
            or value.shape not in ((360, 640, 3), (720, 1280, 3), (352, 624, 3))):
        raise ValueError("Invalid camera packet")
    return value


def edge(crop, rising, minimum):
    """Horizontal location of a vertical wall edge, averaged over several rows."""
    line = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY).mean(axis=0)
    slope = line[3:] - line[:-3] if rising else line[:-3] - line[3:]
    peak = int(slope.argmax())
    if slope[peak] < minimum:
        raise ValueError("Missing wall edge")
    return peak + 2


def check_stack(ordered, at_home, anchor):
    # The upper box moves across the left side of the far view. The lower
    # right edge there and the lower left edge in the near view stay exposed.
    far, near = ordered
    right = 481 + edge(far[216:251, 481:517], True, 6)
    left = 272 + edge(near[320:360, 272:314], False, 4)
    walls = (far[225:250, 390:482], near[326:355, 340:555])
    levels = np.array([w.mean() for w in walls])
    current = np.array([right, left, *levels])
    if anchor is not None and np.any(abs(current - anchor) > [5, 5, 10, 10]):
        raise ValueError("Lower box or exposure changed")

    scores = [cv2.matchTemplate(cv2.cvtColor(im[:122, 300:405], cv2.COLOR_RGB2GRAY),
                                ref, cv2.TM_CCOEFF_NORMED).max()
              for im, ref in zip(ordered, vision.HOME)]
    if not at_home:
        if max(scores) >= .91:
            raise ValueError("Stale home view during motion")
        return current
    if min(scores) < .91:
        raise ValueError("Inconsistent home projections")

    # A joint two-lid fit can follow just the stronger shoulder. Check the
    # upper corners independently and require compatible disparity, exposure
    # and apparent width on this calibrated portion of the work surface.
    x = 332 + edge(far[151:182, 332:375], False, 18)
    y = 272 + edge(near[202:233, 272:312], False, 6)
    if not (55 <= x - y <= 64 and 138 <= right - x <= 150 and -2 <= left - y <= 8
            and 26 < levels[1] - levels[0] < 40 and 180 < levels[0] < 220
            and max(w.std() for w in walls) < 14):
        raise ValueError("Inconsistent stack projections")
    return current


def advance(k, obs, pair, bound):
    setup = bound is None or bound.session.program is None
    q = np.asarray(obs[k.JOINT_POSITION])
    grip = np.asarray(obs[k.GRIPPER_POSITION])
    if (q.dtype.kind not in "iuf" or q.shape not in ((7,), (1, 7))
            or not np.isfinite(q).all() or np.any(q < LOWER) or np.any(q > UPPER)
            or grip.dtype.kind not in "iuf" or grip.size != 1 or not -.05 <= grip.item() <= .05):
        raise ValueError("Invalid measured arm or open gripper")
    at_home = np.max(np.abs(q - HOME)) <= .05
    # This push ends away from home. A reset must never resume its generator.
    if (setup and not at_home) or (not setup and at_home and
                                  np.max(np.abs(bound.session.q - HOME)) > .05):
        raise ValueError("Unexpected home posture")
    if k.WRIST in obs:
        camera(obs[k.WRIST])
    if pair[0].shape != pair[1].shape or np.array_equal(*pair):
        raise ValueError("Inconsistent shoulders")
    a, b = vision.rgb_pair(pair)
    if bound is None:
        ordered, _ = vision.ordered((a, b))
        anchor = check_stack(ordered, True, None)
    else:
        ordered = (b, a) if bound.session.info["swapped"] else (a, b)
        check_stack(ordered, at_home, bound.lower_box)
    packet = {k.PROMPT: obs[k.PROMPT], k.EXTERIOR: a, k.EXTERIOR_2: b, k.JOINT_POSITION: q}
    if bound is None:
        selection = rc7.start(packet, keys=k, enabled=(BOXES,))
        if selection is None:
            raise ValueError("Stack geometry uncertain")
        bound, reply = selection
        bound.lower_box = anchor
    else:
        reply = bound.infer(packet)
    rows = reply[k.ACTION]
    if (rows.dtype != np.float32 or rows.ndim != 2 or rows.shape[1] != 8
            or not 1 <= len(rows) <= 18 or not np.isfinite(rows).all()
            or np.any(rows[:, :7] < LOWER) or np.any(rows[:, :7] > UPPER)
            or np.any(rows[:, 7] != 0)):
        raise ValueError("Invalid push command")
    return bound, reply


def install(router):
    previous, k = router.infer, router.keys
    text = rc7.normalize(BOXES)
    if (getattr(router, "_box_stack_installed", False) or text in router.ROUTES
            or router.policy.ROUTES.get(text) != "unstack_boxes"
            or "unstack_boxes" not in router.lab_repair.MOLMO_SKILLS):
        raise ValueError("Expected the existing Molmo stack route only")

    def refuse(owner, obs):
        owner._box_stack = None
        owner._lab_fallback = True
        return router.policy.original_infer(owner, obs)

    def infer(owner, obs):
        bound = getattr(owner, "_box_stack", None)
        matches = rc7.normalize(obs.get(k.PROMPT)) == text
        if getattr(owner, "_box_stack_delegate", False) or (bound is None and not matches):
            return previous(owner, obs)
        if not matches or getattr(owner, "_lab_fallback", False):
            return refuse(owner, obs)
        if bound is None and (getattr(owner, "_queries", 0) or
                              any(getattr(owner, attr, None) is not None for attr in ACTIVE)):
            return refuse(owner, obs)
        try:
            pair = tuple(camera(obs[key]) for key in (k.EXTERIOR, k.EXTERIOR_2))
            if bound is None:
                room = router.lab_repair.recorded_room([router.policy.rgb(im) for im in pair])
                if room and room[0] == "molmo":
                    owner._box_stack_delegate = True
            if not getattr(owner, "_box_stack_delegate", False):
                bound, reply = advance(k, obs, pair, bound)
        except router.RECOVERABLE + (IndexError, StopIteration):
            return refuse(owner, obs)
        # Keep the original route and model outside our recovery boundary.
        if getattr(owner, "_box_stack_delegate", False):
            return previous(owner, obs)
        owner._box_stack = bound
        owner._queries += 1
        return reply

    router._box_stack_installed = True
    router.infer = infer
