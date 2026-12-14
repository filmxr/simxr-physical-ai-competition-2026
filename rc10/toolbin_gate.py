"""One stereo-gated tabletop route. All other instructions keep their prior handler."""
import cv2
import numpy as np

from robolab_rc8toolbin import controller


def camera(value):
    if isinstance(value, bytes) and value:
        frame = cv2.imdecode(np.frombuffer(value, np.uint8), cv2.IMREAD_UNCHANGED)
        if frame is None or frame.ndim != 3:
            raise ValueError("Invalid encoded camera")
        value = frame[:, :, ::-1]
    if (not isinstance(value, np.ndarray) or value.dtype != np.uint8
            or value.shape not in ((360, 640, 3), (720, 1280, 3))):
        raise ValueError("Expected RGB shoulders")
    return value


def working_rgb(rgb):
    """Match the native uint8 2x linear resize, including vertical truncation.

    Some OpenCV builds round the last bit differently, moving the lip peak.
    Horizontal weights are 3:1. Truncate each vertical term separately.
    """
    if rgb.shape[0] == 720:
        return rgb
    src = rgb.astype(np.int16)
    h = np.repeat(src * 3, 2, axis=1)
    h[:, 2::2] += src[:, :-1]
    h[:, 1:-1:2] += src[:, 1:]
    h[:, 0] += src[:, 0]
    h[:, -1] += src[:, -1]
    v = np.repeat(3 * h // 4, 2, axis=0)
    h //= 4
    v[2::2] += h[:-1]
    v[1:-1:2] += h[1:]
    v[0] += h[0]
    v[-1] += h[-1]
    return ((v + 2) // 4).astype(np.uint8)


def packet(router, obs, setup):
    k = router.keys
    q = np.asarray(obs[k.JOINT_POSITION])
    grip = np.asarray(obs[k.GRIPPER_POSITION])
    if (q.dtype.kind not in "iuf" or q.shape not in ((7,), (1, 7))
            or not np.isfinite(q).all() or np.any(q < router.policy.LOWER - .005)
            or np.any(q > router.policy.UPPER + .005) or grip.dtype.kind not in "iuf"
            or grip.size != 1 or not -.05 <= grip.item() <= 1.05
            or (setup and grip.item() > .05)):
        raise ValueError("Invalid measured arm or gripper")
    a, b = (camera(obs[key]) for key in router.CAMERAS)
    if a.shape != b.shape or np.array_equal(a, b):
        raise ValueError("Inconsistent shoulders")
    if k.WRIST in obs:
        wrist = camera(obs[k.WRIST])
        if np.array_equal(wrist, a) or np.array_equal(wrist, b):
            raise ValueError("Duplicated wrist")
    return (a, b), q.reshape(7).astype(float)


def plan(router, pair):
    if router.match_studio(pair) is None:
        raise ValueError("Uncertain studio cameras")
    views = tuple(map(working_rgb, pair))
    info, steps = controller.plan(controller.HAMMERS, views)
    if info["swapped"] != router.match_studio(views):
        raise ValueError("Inconsistent camera order")
    # Both handles should have comparable matching residuals between views.
    # This rejects a pre-settle shoulder paired with a settled one even when
    # a least-squares triangulation happens to fall within the height band.
    scores = info["scores"]
    losses = 1 - np.minimum(scores["red"], scores["handle"])
    if max(losses) > 5 * (min(losses) + .001):
        raise ValueError("Inconsistent handle evidence")
    return info, steps


def patches(pair, reverse):
    ordered = pair[::-1] if reverse else pair
    left, right = (im if im.shape[0] == 360 else cv2.resize(im, (640, 360)) for im in ordered)
    # Inspect the outside bin wall and the neighboring bin, away from the
    # moving handles. Keep both camera backgrounds anchored to the start.
    return (left[189:239, 223:275], right[135:226, 313:409],
            left[40:180, 20:205], right[40:180, 440:625])


class Session:
    def __init__(self, router, pair):
        self.info, _ = plan(router, pair)
        self.shape = pair[0].shape
        self.anchor = tuple(v.copy() for v in patches(pair, self.info["swapped"]))
        self.program = None

    def advance(self, router, pair, q):
        if pair[0].shape != self.shape:
            raise ValueError("Camera resolution changed")
        reverse = self.info["swapped"]
        for initial, now, limit in zip(self.anchor, patches(pair, reverse), (18, 14, 14, 14)):
            if cv2.absdiff(now, initial).mean() > limit:
                raise ValueError("Bin scene or camera changed")
        # Replan after the four stationary ticks. During the draw the tools
        # are occluded. Recheck stereo if either home mount reappears.
        ordered = pair[::-1] if reverse else pair
        if self.program is None or any(home_mount(im, i) for i, im in enumerate(ordered)):
            info, steps = plan(router, pair)
            if info["swapped"] != reverse or np.linalg.norm(
                    np.subtract(info["translation"], self.info["translation"])) > .007:
                raise ValueError("Bin moved between observations")
            if self.program is None:
                self.info = info
                self.program = router.timing_desk.cube_steps(
                    self, steps, router.CUBE_TOOL, router.CUBE_ROTATION, router.joint_row)
        self.q = q
        return next(self.program)


def home_mount(im, i):
    frame = cv2.resize(im, (1280, 720)) if im.shape[0] == 360 else im
    crop = controller.mount(frame, i)[:, :, ::-1]
    ref = controller.reference("mount", i)
    return cv2.matchTemplate(crop, ref, cv2.TM_CCOEFF_NORMED)[0, 0] > .89


def install(router):
    previous, k = router.infer, router.keys
    key = router.normalize(controller.HAMMERS)
    if (getattr(router, "_toolbin_installed", False) or key in router.ROUTES
            or key in router.policy.ROUTES or key in getattr(router, "_drawer_pack_prompts", ())):
        raise ValueError("Tool instruction already registered")

    def refuse(owner, obs):
        owner._toolbin = None
        owner._lab_fallback = True
        return router.policy.original_infer(owner, obs)

    def infer(owner, obs):
        session = getattr(owner, "_toolbin", None)
        raw = obs.get(k.PROMPT)
        match = isinstance(raw, str) and raw == controller.HAMMERS
        if session is None and not match:
            return previous(owner, obs)
        if not match or getattr(owner, "_lab_fallback", False):
            return refuse(owner, obs)
        if session is None and (getattr(owner, "_queries", 0) or any(
                getattr(owner, name, None) is not None for name in (
                    "_standard", "_lab_operator", "_native_route", "_drawer_session",
                    "_drawer_pack_session", "_review_instruction", "_expanded_prompt",
                    "_rc8pairs_session", "_cup_blue"))):
            return refuse(owner, obs)
        try:
            pair, q = packet(router, obs, session is None or session.program is None)
            if session is None:
                session = Session(router, pair)
                action = np.repeat(np.r_[q, 0.].astype(np.float32)[None], 4, axis=0)
            else:
                action = session.advance(router, pair, q)
            if (action.dtype != np.float32 or action.ndim != 2 or action.shape[1] != 8
                    or not 1 <= len(action) <= 18 or not np.isfinite(action).all()
                    or np.any(action[:, :7] < router.policy.LOWER - .005)
                    or np.any(action[:, :7] > router.policy.UPPER + .005)
                    or np.any(action[:, 7] < 0) or np.any(action[:, 7] > 1)):
                raise ValueError("Invalid tool command")
        except router.RECOVERABLE + (IndexError, StopIteration, OSError):
            return refuse(owner, obs)
        owner._toolbin = session
        owner._queries = getattr(owner, "_queries", 0) + 1
        return {k.ACTION: action}

    router._toolbin_installed = True
    router.infer = infer
