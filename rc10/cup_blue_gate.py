"""One optional, observation-only binding for the frozen laboratory cup."""
import cv2
import numpy as np

from robolab_lab_rc8cuplive import LOWER, UPPER, rc7, vision
from robolab_lab_rc8cuplive.controller import CUP

HOME = np.array([-.029, -.267, -.052, -1.645, -.054, 1.579, .089])
ACTIVE = ("_standard", "_lab_operator", "_native_route", "_drawer_session",
          "_review_instruction", "_expanded_prompt", "_rc8pairs_session")


def camera(value):
    if isinstance(value, bytes) and value:
        bgr = cv2.imdecode(np.frombuffer(value, np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("Invalid camera encoding")
        value = bgr[:, :, ::-1]
    if (not isinstance(value, np.ndarray) or value.dtype != np.uint8
            or value.shape not in ((360, 640, 3), (352, 624, 3), (720, 1280, 3))):
        raise ValueError("Invalid camera packet")
    return value


def packet(obs, k, setup):
    q = np.asarray(obs[k.JOINT_POSITION])
    grip = np.asarray(obs[k.GRIPPER_POSITION])
    if (q.dtype.kind not in "iuf" or q.shape not in ((7,), (1, 7))
            or not np.isfinite(q).all() or np.any(q < LOWER - .005) or np.any(q > UPPER + .005)
            or grip.dtype.kind not in "iuf" or grip.size != 1
            or not -.05 <= grip.item() <= 1.05):
        raise ValueError("Invalid arm or gripper")
    if setup and (np.max(np.abs(q - HOME)) > .05 or grip.item() > .05):
        raise ValueError("Gripper must start open at home")
    a, b = camera(obs[k.EXTERIOR]), camera(obs[k.EXTERIOR_2])
    if a.shape != b.shape or np.array_equal(a, b):
        raise ValueError("Inconsistent shoulders")
    if k.WRIST in obs:
        camera(obs[k.WRIST])
    a, b = vision.rgb_pair((a, b))
    return {k.PROMPT: obs[k.PROMPT], k.EXTERIOR: a, k.EXTERIOR_2: b, k.JOINT_POSITION: q}


def check_pair(pair, session, setup):
    # The arm can hide the rim in motion. Recheck the target whenever the
    # home hand reappears, including a same-room switch after planning.
    info = session.info
    ordered = pair[::-1] if info["swapped"] else pair
    scores = []
    for image, ref in zip(ordered, vision.HOME):
        crop = cv2.cvtColor(image[:122, 300:405], cv2.COLOR_RGB2GRAY)
        scores.append(cv2.matchTemplate(crop, ref, cv2.TM_CCOEFF_NORMED).max())
    if not setup and max(scores) < .94:
        return
    if min(scores) < .94 or abs(scores[0] - scores[1]) > .02:
        raise ValueError("Inconsistent home projections")
    # Allow less change than the moving-arm check when the hand is at home.
    small = np.stack([cv2.resize(im, (64, 36), interpolation=cv2.INTER_AREA) for im in pair])
    if np.minimum(np.abs(session.anchor - small), 32).mean((1, 2, 3)).max() >= 4:
        raise ValueError("Changed setup views")
    center = np.asarray(info["center"])
    if not setup:
        current, _ = vision.cup(ordered)
        if np.linalg.norm(current - center) > .018:
            raise ValueError("Cup layout changed")
    # Apply the calibrated reach limit to the end of the 160 mm carry too.
    if not center[0] + .160 < .525:
        raise ValueError("Cup would leave the calibrated region")
    # Check the near rim independently at nominal height. Mixing layouts
    # can produce a plausible stereo fit at the wrong height.
    u, v = np.rint(vision.project(np.r_[center, vision.TABLE + .075])[1]).astype(int)
    if not (10 <= u < 630 and 44 <= v < 360):
        raise ValueError("Unseen rim")
    h, s, val = vision.hsv(ordered[1][v-44:v, u-10:u+11])
    rows = np.nonzero((h >= 87) & (h <= 115) & (s > 67) & (val > 58))[0]
    if not rows.size or not 10 <= 44 - rows.min() <= 25:
        raise ValueError("Near rim disagrees with stereo")


def install(router):
    previous, k = router.infer, router.keys
    text = rc7.normalize(CUP)
    # RC2 has a dormant "blue" alias. Never enable it or replace a live skill.
    skill = router.policy.ROUTES.get(text)
    if (getattr(router, "_cup_blue_installed", False) or text in router.ROUTES
            or (skill is not None and (skill != "blue" or skill in router.lab_repair.MOLMO_SKILLS))):
        raise ValueError("Conflicting cup registration")

    def refuse(owner, obs):
        owner._cup_blue = None
        owner._lab_fallback = True
        return router.policy.original_infer(owner, obs)

    def infer(owner, obs):
        bound = getattr(owner, "_cup_blue", None)
        matches = rc7.normalize(obs.get(k.PROMPT)) == text
        if bound is None and not matches:
            return previous(owner, obs)
        if not matches or getattr(owner, "_lab_fallback", False):
            return refuse(owner, obs)
        if bound is None and (getattr(owner, "_queries", 0) or
                              any(getattr(owner, attr, None) is not None for attr in ACTIVE)):
            return refuse(owner, obs)
        try:
            setup = bound is None or bound.session.program is None
            data = packet(obs, k, setup)
            if bound is None:
                selected = rc7.start(data, keys=k, enabled=(CUP,))
                if selected is None:
                    raise ValueError("No stereo match")
                bound, reply = selected
            else:
                reply = bound.infer(data)
            check_pair((data[k.EXTERIOR], data[k.EXTERIOR_2]), bound.session, setup)
            rows = reply[k.ACTION]
            if (rows.dtype != np.float32 or rows.ndim != 2 or rows.shape[1] != 8
                    or not 1 <= len(rows) <= 18 or not np.isfinite(rows).all()
                    or np.any(rows[:, :7] < LOWER - .005) or np.any(rows[:, :7] > UPPER + .005)
                    or not np.isin(rows[:, 7], (0., 1.)).all()):
                raise ValueError("Invalid cup command")
        except router.RECOVERABLE + (IndexError, StopIteration):
            return refuse(owner, obs)
        owner._cup_blue = bound
        owner._queries += 1
        return reply

    router._cup_blue_installed = True
    router.infer = infer
