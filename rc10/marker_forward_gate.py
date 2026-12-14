"""Conservative admission and continuity checks for the paired marker motion."""
import cv2
import numpy as np

from pose_ik import panda_flange
from robolab_lab_rc8marker import LOWER, MARKER, Session, UPPER, rc7, vision


ACTIVE = ("_standard", "_lab_operator", "_native_route", "_drawer_session",
          "_review_instruction", "_expanded_prompt", "_rc8pairs_session", "_cup_blue")


def camera(value):
    if isinstance(value, bytes) and value:
        bgr = cv2.imdecode(np.frombuffer(value, np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("Undecodable camera")
        value = bgr[:, :, ::-1]
    if (not isinstance(value, np.ndarray) or value.dtype != np.uint8
            or value.shape not in ((720, 1280, 3), (360, 640, 3), (352, 624, 3))):
        raise ValueError("Invalid camera format")
    return value


def packet(obs, keys, session):
    q = np.asarray(obs[keys.JOINT_POSITION])
    grip = np.asarray(obs[keys.GRIPPER_POSITION])
    if (q.dtype.kind not in "iuf" or q.shape not in ((7,), (1, 7))
            or not np.isfinite(q).all() or np.any(q < LOWER - .005) or np.any(q > UPPER + .005)
            or grip.dtype.kind not in "iuf" or grip.size != 1
            or not -.05 <= grip.item() <= 1.05 or (session.program is None and grip.item() > .05)):
        raise ValueError("Invalid arm or gripper")
    a, b = camera(obs[keys.EXTERIOR]), camera(obs[keys.EXTERIOR_2])
    if a.shape != b.shape or a.shape != getattr(session, "resolution", a.shape) or np.array_equal(a, b):
        raise ValueError("Inconsistent shoulders")
    if keys.WRIST in obs:
        camera(obs[keys.WRIST])
    session.resolution = a.shape
    return vision.rgb_pair((a, b)), q.astype(float).reshape(7)


def check_marker(pair, center, max_gap=23):
    # A pan or a diagonal pen can also darken the near crop. Require both
    # ends of a horizontal barrel at the height predicted by the far view.
    x, y = vision.project(np.r_[center, vision.TABLE + .009])[1]
    _, s, v = vision.hsv(pair[1])
    ends = vision.components((v < 128) & (s < 88), (24, 30000), (240, 265, 520, 360))
    if len(ends) != 2:
        raise ValueError("Ambiguous near silhouette")
    left, right = sorted((p for _, p in ends), key=lambda p: p[:, 0].mean())
    pixels = np.vstack((left, right))
    width, height = np.ptp(pixels, axis=0)
    if not (54 <= width <= 95 and 5 <= height <= 19
            and abs(pixels[:, 0].min() + width / 2 - x) <= 12
            and 0 <= y - pixels[:, 1].min() <= 10
            and 2 <= right[:, 0].min() - left[:, 0].max() <= max_gap):
        raise ValueError("Marker projections disagree")


def check_views(pair, q, session, setup):
    # The moving hand obscures the barrel. Use measured joints to check
    # the dark gripper collar in both views even after leaving home.
    ordered = pair[::-1] if session.info["swapped"] else pair
    flange = panda_flange(q)
    collar = vision.project(flange[:3, 3] + .042 * flange[:3, 2])
    scores = []
    for im, ref, (u, v) in zip(ordered, vision.HOME, np.rint(collar).astype(int)):
        if not (12 <= u < 628 and 12 <= v < 348):
            raise ValueError("Hand outside calibrated views")
        crop = im[v-12:v+13, u-12:u+13]
        if np.count_nonzero(crop.max(axis=2) < 150) < 65:
            raise ValueError("Missing projected hand")
        cap = cv2.cvtColor(im[:122, 300:405], cv2.COLOR_RGB2GRAY)
        scores.append(cv2.matchTemplate(cap, ref, cv2.TM_CCOEFF_NORMED).max())
    if not setup and max(scores) < .94:
        return
    if min(scores) < .94 or abs(scores[0] - scores[1]) > .014:
        raise ValueError("Inconsistent home projections")
    small = np.stack([cv2.resize(im, (64, 36), interpolation=cv2.INTER_AREA) for im in pair])
    if np.minimum(np.abs(session.anchor - small), 32).mean((1, 2, 3)).max() >= 4:
        raise ValueError("Changed home scene")
    center = session.info["center"]
    if not setup:
        vision.clear_table(ordered)
        current, _ = vision.marker(ordered)
        if np.linalg.norm(current - center) > .018:
            raise ValueError("Changed marker layout")
    check_marker(ordered, center)


def install(router):
    previous, keys = router.infer, router.keys
    text = rc7.normalize(MARKER)
    skill = router.policy.ROUTES.get(text)
    if (getattr(router, "_marker_forward_installed", False) or text in router.ROUTES
            or (skill is not None and (skill != "marker" or skill in router.lab_repair.MOLMO_SKILLS))):
        raise ValueError("Conflicting marker route")

    def refuse(owner, obs):
        owner._rc8marker_session = None
        owner._lab_fallback = True
        return router.policy.original_infer(owner, obs)

    def infer(owner, obs):
        session = getattr(owner, "_rc8marker_session", None)
        matches = rc7.normalize(obs.get(keys.PROMPT)) == text
        if session is None and not matches:
            return previous(owner, obs)
        if not matches or getattr(owner, "_lab_fallback", False):
            return refuse(owner, obs)
        if session is None:
            if getattr(owner, "_queries", 0) or any(getattr(owner, k, None) is not None for k in ACTIVE):
                return refuse(owner, obs)
            session = Session()
        try:
            setup = session.program is None
            pair, q = packet(obs, keys, session)
            # Use exactly the native entry point and withhold the reply until
            # all checks pass. No other specialist may take over a refusal.
            # A reset can briefly wash out the marker. Only a home hold
            # is allowed before both ordinary setup checks pass afresh.
            if hasattr(session, "retry_order"):
                if vision.ordered(pair)[1] != session.retry_order:
                    raise ValueError("Shoulders changed during reset")
                del session.retry_order
            try:
                rows = session.advance(MARKER, pair, q)
            except ValueError as exc:
                if (str(exc) != "Marker silhouette not isolated"
                        or getattr(owner, "_rc8marker_session", None) is not None
                        or getattr(owner, "_queries", 0)):
                    raise
                # Require the barrel in color before retrying its dark mask.
                ordered, order = vision.ordered(pair)
                h, s, v = vision.hsv(ordered[0])
                teal = (h > 72) & (h < 114) & (s > 47) & (v > 40)
                parts = vision.components(teal, (45, 210), (363, 199, 500, 304))
                if len(parts) != 1:
                    raise
                width, height = np.ptp(parts[0][1], axis=0)
                if not (12 <= width <= 31 and 8 <= height <= 20):
                    raise
                session = Session()
                session.retry_order = order
                vision.clear_table(ordered)
                pts = parts[0][1]
                center = vision.plane((pts.min(0) + pts.max(0)) * .5, vision.TABLE + .009)
                # The clipped tips allow a wider apparent gap only during the reset hold.
                check_marker(ordered, center, max_gap=27)
                rows = np.tile(np.r_[q, 0.].astype(np.float32), (4, 1))
            else:
                check_views(pair, q, session, setup)
            if (rows.dtype != np.float32 or rows.ndim != 2 or rows.shape[1] != 8
                    or not 1 <= len(rows) <= 18 or not np.isfinite(rows).all()
                    or np.any(rows[:, :7] < LOWER - .005) or np.any(rows[:, :7] > UPPER + .005)
                    or not np.isin(rows[:, 7], (0., 1.)).all()):
                raise ValueError("Invalid marker command")
        except rc7.RECOVERABLE + (IndexError, StopIteration):
            return refuse(owner, obs)
        owner._rc8marker_session = session
        owner._queries = getattr(owner, "_queries", 0) + 1
        return {keys.ACTION: rows}

    router._marker_forward_installed = True
    router.infer = infer
