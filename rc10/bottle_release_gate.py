"""One optional, observation-only bottle route around the frozen R2 adapter."""
import cv2
import numpy as np

from robolab_lab_rc8bottlerelease import LOWER, UPPER, rc7, vision
from robolab_lab_rc8bottlerelease.controller import BOTTLE


HOME = np.array([-.029, -.267, -.052, -1.645, -.054, 1.579, .089])
ACTIVE = ("_standard", "_lab_operator", "_native_route", "_drawer_session",
          "_review_instruction", "_expanded_prompt", "_rc8pairs_session",
          "_drawer_pack_session", "_cup_blue", "_more_skill", "_box_stack",
          "_rc8marker_session", "_tableware_prompt", "_toolbin", "_book_session")


def camera(image):
    if isinstance(image, bytes) and image:
        bgr = cv2.imdecode(np.frombuffer(image, np.uint8), cv2.IMREAD_COLOR)
        if bgr is not None:
            image = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if not isinstance(image, np.ndarray):
        raise ValueError("Missing or damaged camera")
    return vision.rgb640(image), image.shape


def dish(image):
    h, s, v = vision.hsv(image)
    return ((h < 12) | (h > 169)) & (s > 70) & (v > 25), v


def check_wrist(wrist, near):
    """At home the pale barrel divides the plate into two visible red arcs."""
    h, s, v = vision.hsv(wrist)
    blue = (h >= 97) & (h <= 136) & (s > 96) & (v > 45)
    red, _ = dish(wrist)
    cap, pixels = vision.single(vision.components(blue, (90, 600), (0, 0, 640, 200)))
    x, y = np.rint(cap).astype(int)
    if not (250 < x < 320 and 70 < y < 130 and np.all((np.ptp(pixels, axis=0) >= 10))):
        raise ValueError("Unclear wrist cap")
    arcs = vision.components(red, (1200, 10000), (0, 0, 400, 180))
    if len(arcs) != 2:
        raise ValueError("Missing wrist plate")
    (top, _), (bottom, _) = sorted(arcs, key=lambda a: a[0][1])
    pale = (v > 155) & (s < 65)
    if not (15 < x-top[0] < 75 and 45 < y-top[1] < 105
            and 60 < x-bottom[0] < 130 and abs(y-bottom[1]) < 30
            and pale[y-52:y-18, x-114:x-55].mean() > .8):
        raise ValueError("Wrist bottle and plate disagree")
    # A shoulder and a wrist can each show a plausible bottle in different
    # lighting. Compare the exposed plate in both views before accepting.
    mask, light = dish(near)
    _, points = vision.single(vision.components(mask, (230, 8800), (245, 155, 550, 360)))
    if abs(np.median(light[points[:, 1], points[:, 0]]) - np.median(v[red])) > 35:
        raise ValueError("Inconsistent plate lighting")


def advance(k, obs, bound):
    q = np.asarray(obs[k.JOINT_POSITION])
    grip = np.asarray(obs[k.GRIPPER_POSITION])
    if (q.dtype.kind not in "iuf" or q.shape not in ((7,), (1, 7))
            or not np.isfinite(q).all() or np.any(q < LOWER) or np.any(q > UPPER)
            or grip.dtype.kind not in "iuf" or grip.size != 1 or not 0 <= grip.item() <= 1):
        raise ValueError("Invalid measured arm or gripper")
    a, size = camera(obs[k.EXTERIOR])
    b, other = camera(obs[k.EXTERIOR_2])
    if size != other or np.array_equal(a, b):
        raise ValueError("Inconsistent shoulders")
    # Native two-camera streams have no wrist. Never substitute a frame or
    # silently drop a third camera once supplied.
    wrist = None
    if k.WRIST in obs:
        wrist, wrist_size = camera(obs[k.WRIST])
        if (wrist_size != size or np.ptp(wrist) < 12
                or np.array_equal(wrist, a) or np.array_equal(wrist, b)):
            raise ValueError("Invalid wrist")
    mode = size, wrist is not None
    preparing = bound is None or bound.session.program is None
    if preparing and (np.max(np.abs(q-HOME)) > .035 or grip.item() > .05):
        raise ValueError("Expected home posture and open fingers")
    # Only the public instruction, shoulder RGB and measured joints go to R2.
    packet = {k.PROMPT: obs[k.PROMPT], k.EXTERIOR: a, k.EXTERIOR_2: b, k.JOINT_POSITION: q}
    if bound is None:
        result = rc7.start(packet, enabled=(BOTTLE,), keys=k)
        if result is None:
            raise ValueError("Bottle route refused")
        bound, reply = result
        bound.camera_mode = mode
        bound.initial_center = bound.session.info["center"]
    else:
        if mode != bound.camera_mode:
            raise ValueError("Camera set changed")
        reply = bound.infer(packet)
    if preparing:
        info = bound.session.info
        if np.linalg.norm(np.subtract(info["center"], bound.initial_center)) > .004:
            raise ValueError("Bottle moved during setup")
        if wrist is not None:
            check_wrist(wrist, a if info["swapped"] else b)
    rows = reply[k.ACTION]
    if (rows.dtype != np.float32 or rows.ndim != 2 or rows.shape[1] != 8
            or not 1 <= len(rows) <= 18 or not np.isfinite(rows).all()
            or np.any(rows[:, :7] < LOWER) or np.any(rows[:, :7] > UPPER)
            or not np.isin(rows[:, 7], (0., 1.)).all()):
        raise ValueError("Invalid bottle command")
    return bound, reply


def install(router):
    previous, k = router.infer, router.keys
    text = rc7.normalize(BOTTLE)
    if (getattr(router, "_bottle_release_installed", False)
            or text in router.ROUTES or text in router.policy.ROUTES):
        raise ValueError("Bottle route conflict")

    def refuse(owner, obs):
        owner._bottle_release = None
        owner._bottle_retired = owner._lab_fallback = True
        return router.policy.original_infer(owner, obs)

    def infer(owner, obs):
        if getattr(owner, "_bottle_retired", False):
            return refuse(owner, obs)
        bound = getattr(owner, "_bottle_release", None)
        matches = rc7.normalize(obs.get(k.PROMPT)) == text
        if bound is None and not matches:
            return previous(owner, obs)
        if not matches or getattr(owner, "_lab_fallback", False):
            return refuse(owner, obs)
        if bound is None and (getattr(owner, "_queries", 0) or
                              any(getattr(owner, name, None) is not None for name in ACTIVE)):
            return refuse(owner, obs)
        try:
            bound, reply = advance(k, obs, bound)
        except Exception:
            # Retire partially consumed plans. Do not retry the model call.
            return refuse(owner, obs)
        owner._bottle_release = bound
        owner._queries = getattr(owner, "_queries", 0) + 1
        return reply

    router._bottle_release_installed = True
    router.infer = infer
