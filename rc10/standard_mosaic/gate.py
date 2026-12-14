"""Restrict the frozen mosaic adapter to a consistent pair and arm start."""
import cv2
import numpy as np

from . import controller, enable_validated


def camera(value):
    if isinstance(value, bytes) and value:
        decoded = cv2.imdecode(np.frombuffer(value, np.uint8), cv2.IMREAD_UNCHANGED)
        if decoded is None or decoded.ndim != 3 or decoded.shape[2] != 3:
            raise ValueError("Invalid encoded camera")
        value = cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)
    if (not isinstance(value, np.ndarray) or value.dtype != np.uint8 or
            value.shape not in ((360, 640, 3), (352, 624, 3), (720, 1280, 3))):
        raise ValueError("Expected RGB camera")
    return value


def check_hand(pair, tool):
    # The same mosaic and bowl can be visible from two different arm starts.
    # Project the gripper body 80 mm behind the tip into each calibrated view.
    # Only search locally around the projection to allow for perspective change.
    point = tool[:3, 3] - .080 * tool[:3, 2]
    refs, _, calibration = controller._reference()
    centers = ((416, 81), (254, 101))
    for image, ref, view, (x, y) in zip(pair, refs, controller.views, centers):
        extrinsic, fov = calibration[view]
        matrix = np.asarray(extrinsic)
        local = matrix[:3, :3].T @ (point - matrix[:3, 3])
        if local[2] <= 0:
            raise ValueError("Hand behind camera")
        scale = 176 / np.tan(np.deg2rad(fov / 2)) / local[2]
        u, v = np.rint(local[:2] * scale + [311.5, 175.5]).astype(int)
        if max(abs(x - u), abs(y - v)) > 25:
            raise ValueError("Hand outside start region")
        crop = image[v-41:v+41, u-41:u+41]
        template = ref[y-37:y+37, x-37:x+37]
        score = cv2.matchTemplate(crop, template, cv2.TM_CCOEFF_NORMED).max()
        if not score >= .80:
            raise ValueError("Shoulder disagrees with measured hand")


def checked_packet(router, obs, session):
    k = router.keys
    q = np.asarray(obs[k.JOINT_POSITION])
    grip = np.asarray(obs[k.GRIPPER_POSITION])
    if (q.dtype.kind not in "iuf" or q.shape not in ((7,), (1, 7))
            or not np.isfinite(q).all() or np.any(q < router.policy.LOWER)
            or np.any(q > router.policy.UPPER) or grip.dtype.kind not in "iuf"
            or grip.size != 1 or not 0 <= grip.item() <= 1):
        raise ValueError("Invalid measured arm or gripper")
    q = q.reshape(7).astype(float)
    a, b = [camera(obs[key]) for key in router.CAMERAS]
    if a.shape != b.shape or np.array_equal(a, b):
        raise ValueError("Inconsistent shoulders")
    packet = {k.PROMPT: obs[k.PROMPT], k.JOINT_POSITION: q, k.GRIPPER_POSITION: grip,
              k.EXTERIOR: a, k.EXTERIOR_2: b}
    # The native adapter requires wrist RGB at each feedback decision. The
    # compact native archive omits wrist frames on the other requests.
    if obs.get(k.WRIST) is not None:
        wrist = camera(obs[k.WRIST])
        if np.array_equal(wrist, a) or np.array_equal(wrist, b) or np.ptp(wrist) < 12:
            raise ValueError("Invalid wrist view")
        packet[k.WRIST] = wrist

    pair = [router.policy.rgb(image) for image in (a, b)]
    if session is None:
        ordered = controller._match(dict(zip(controller.views, pair)))
        reverse = ordered[0] is pair[1]
    else:
        reverse = session.reverse
        ordered = pair[::-1] if reverse else pair
    # Unobstructed room edges stay visible when the arm hides the landmarks.
    # Compare each slot to its own fixed calibration throughout the episode.
    walls = []
    for image, ref, cols in zip(ordered, controller._reference()[0], (slice(0, 86), slice(490, 615))):
        wall = image[60:345, cols]
        if cv2.absdiff(wall, ref[60:345, cols]).mean() > 3:
            raise ValueError("Changed shoulder scene or order")
        walls.append(cv2.mean(wall)[:3])
    if session is None or session.program is None:
        # Both views expose the same uniform wall. A mismatched color cast
        # can expose a splice even when the robot is in the same posture.
        if np.max(np.abs(np.subtract(*walls))) > .9:
            raise ValueError("Inconsistent shoulder exposure")
        if grip.item() > .05 or (session is not None and np.max(np.abs(q - session.q)) > .025):
            raise ValueError("Arm moved during setup or gripper closed")
        check_hand(ordered, router.panda_flange(q) @ router.PICK_TOOL)
    return packet, reverse


def install(router):
    """Add one standard route. Preserve the prior infer chain and its fallback."""
    previous = router.infer
    text = controller.PROMPT
    if text in router.policy.ROUTES or text in router.ROUTES:
        raise ValueError("Mosaic route conflict")
    enable_validated(router)
    spec = router.ROUTES[text]

    class GuardedSession(router.StandardSession):
        def advance(self, obs):
            if self.spec is not spec:
                return super().advance(obs)
            try:
                packet, self.reverse = checked_packet(router, obs, self if self.steps else None)
                return super().advance(packet)
            except (OSError, IndexError, StopIteration) as error:
                raise ValueError("Invalid mosaic input or plan") from error

    def refuse(owner, obs):
        owner._lab_fallback = True
        return router.policy.original_infer(owner, obs)

    def infer(owner, obs):
        session = getattr(owner, "_standard", None)
        active = session is not None and session.spec is spec
        prompt = obs.get(router.keys.PROMPT)
        matches = router.normalize(prompt) == text
        if not active and not matches:
            return previous(owner, obs)
        if not matches or not isinstance(prompt, str) or getattr(owner, "_lab_fallback", False):
            return refuse(owner, obs)
        if not active and (session is not None or getattr(owner, "_queries", 0)):
            return refuse(owner, obs)
        # Standard infer catches rejected observations, latches fallback and
        # passes the original observation through to the model exactly once.
        return previous(owner, obs)

    router.StandardSession = GuardedSession
    router.infer = infer
