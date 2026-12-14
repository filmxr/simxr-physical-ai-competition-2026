"""Optional RoboLab routes for a camera-gated standard router."""
import cv2
import numpy as np


LAB_HOME = np.array([-.029, -.267, -.052, -1.645, -.054, 1.579, .089])
STUDIO_HOME = np.pi * np.array([0., -.2, 0., -.8, 0., .6, 0.])


def _rgb(value):
    if isinstance(value, bytes):
        value = cv2.imdecode(np.frombuffer(value, np.uint8), cv2.IMREAD_COLOR)
        if value is not None:
            value = cv2.cvtColor(value, cv2.COLOR_BGR2RGB)
    if (not isinstance(value, np.ndarray) or value.dtype != np.uint8 or
            value.shape not in ((360, 640, 3), (720, 1280, 3), (352, 624, 3))):
        raise ValueError("Invalid camera")
    return value


def _packet(router, obs):
    keys = router.keys
    q = np.asarray(obs[keys.JOINT_POSITION])
    grip = np.asarray(obs[keys.GRIPPER_POSITION])
    if (q.dtype.kind not in "iuf" or q.shape not in ((7,), (1, 7)) or
            not np.isfinite(q).all() or np.any(q < router.policy.LOWER - .005) or
            np.any(q > router.policy.UPPER + .005) or grip.size != 1 or
            grip.dtype.kind not in "iuf" or not -.05 <= grip.item() <= 1.05):
        raise ValueError("Invalid arm or gripper")
    a, b = [_rgb(obs[k]) for k in router.CAMERAS]
    if a.shape != b.shape or np.array_equal(a, b):
        raise ValueError("Invalid shoulder pair")
    if keys.WRIST in obs:
        _rgb(obs[keys.WRIST])
    return (a, b), q.reshape(7).astype(float), grip.item()


class _Boxes:
    """Use the archived box planner independently of both canned-food routes."""
    def __init__(self, router, prompt, pair):
        self.router = router
        self.prompt = prompt
        self.anchor = self._small(pair)
        self.program = None
        self.info, _ = self._plan(pair)

    @staticmethod
    def _small(pair):
        return np.stack([cv2.resize(im, (64, 36), interpolation=cv2.INTER_AREA)
                         for im in pair]).astype(np.int16)

    def _plan(self, pair):
        from .boxes import controller
        views = [self.router.mug_router.camera(im) for im in pair]
        reverse = self.router.match_studio(views)
        if reverse is None:
            raise ValueError("Missing studio pair")
        info, path = controller.plan(controller.BOXES, views)
        if reverse != info["swapped"] or info["items"] != ["redbox", "sugar"]:
            raise ValueError("Inconsistent studio or packing layout")
        return info, path

    def advance(self, prompt, pair, q):
        diff = np.minimum(abs(self._small(pair) - self.anchor), 32).mean(axis=(1, 2, 3))
        if max(diff) >= 16:
            raise ValueError("Changed studio views")
        self.q = q
        if self.program is None:
            # Standard cube timing plans again on the first settled frame.
            info, path = self._plan(pair)
            if info["swapped"] != self.info["swapped"] or any(
                    np.linalg.norm(np.subtract(point, self.info["landmarks"][name])) > .015
                    for name, point in info["landmarks"].items()):
                raise ValueError("Packing setup changed")
            self.info = info
            r = self.router
            self.program = r.timing_desk.cube_steps(self, path, r.CUBE_TOOL, r.CUBE_ROTATION, r.joint_row)
        return next(self.program)


def install(router, enabled=()):
    """Wrap the current infer once. No opt-ins, no imports or registration changes."""
    selected = frozenset(enabled)
    if not selected:
        return
    if not selected <= {"bottle", "cube", "lego", "boxes"} or hasattr(router, "_drawer_pack_prompts"):
        raise ValueError("Invalid or repeated drawer/packing registration")
    prompts = {}
    if selected - {"boxes"}:
        from . import lab
        prompts.update((text, kind) for text, kind in lab.PROMPTS.items() if kind in selected)
    if "boxes" in selected:
        from .boxes import controller
        prompts[router.normalize(controller.BOXES)] = "boxes"
    if len(prompts) != len(selected) or prompts.keys() & router.ROUTES.keys():
        raise ValueError("Registration conflict")
    keys = router.keys
    previous = router.infer

    def infer(owner, obs):
        if getattr(owner, "_lab_fallback", False):
            return router.policy.original_infer(owner, obs)
        if getattr(owner, "_drawer_pack_delegate", False):
            return previous(owner, obs)
        session = getattr(owner, "_drawer_pack_session", None)
        raw = obs.get(keys.PROMPT)
        text = router.normalize(raw) if isinstance(raw, str) else ""
        kind = prompts.get(text)
        if session is None and kind is None:
            owner._drawer_pack_delegate = True
            return previous(owner, obs)
        try:
            if session is not None and text != session.prompt:
                raise ValueError("Instruction changed")
            if session is None and (getattr(owner, "_queries", 0) or any(
                    getattr(owner, key, None) is not None for key in
                    ("_standard", "_native_route", "_lab_operator", "_drawer_session",
                     "_review_instruction", "_expanded_prompt"))):
                raise ValueError("Session already started")
            pair, q, grip = _packet(router, obs)
            # The existing middle-cube route owns the same text on the Molmo rig.
            # Only delegate on a positive camera match, never on a failed grasp fit.
            if session is None and kind == "cube":
                room = router.lab_repair.recorded_room([router.policy.rgb(v) for v in pair])
                if room and room[0] == "molmo":
                    owner._drawer_pack_delegate = True
            if not getattr(owner, "_drawer_pack_delegate", False):
                if pair[0].shape[0] == 352:
                    raise ValueError("Uncalibrated RoboLab size")
                if session is None or not getattr(owner, "_drawer_pack_started", False):
                    home = STUDIO_HOME if kind == "boxes" else LAB_HOME
                    if np.max(abs(q - home)) > .08 or grip > .08:
                        raise ValueError("Unexpected home posture")
                if session is None:
                    if kind == "boxes":
                        session = _Boxes(router, text, pair)
                    else:
                        session = lab.Session(text, pair, router.timing_desk, router.CUBE_TOOL,
                                              router.joint_row, bench=False)
                    action = np.repeat(np.r_[q, 0.].astype(np.float32)[None, :], 4, axis=0)
                    owner._drawer_pack_session = session
                else:
                    if kind != "boxes" and not session.sent:
                        # Verify both landmarks again before the first moving reply.
                        info, _ = lab.plan(text, pair)
                        if info["swapped"] != session.info["swapped"] or any(
                                np.linalg.norm(np.subtract(info[key]["xy"], session.info[key]["xy"])) > .015
                                for key in (kind, "middle")):
                            raise ValueError("Drawer setup changed")
                    action = session.advance(text, pair, q)
                    owner._drawer_pack_started = True
                if (action.ndim != 2 or action.shape[1] != 8 or not 1 <= len(action) <= 18
                        or action.dtype != np.float32 or not np.isfinite(action).all()):
                    raise ValueError("Invalid reply")
                owner._queries = getattr(owner, "_queries", 0) + 1
                return {keys.ACTION: action}
        except router.RECOVERABLE + (IndexError, StopIteration, OSError):
            owner._lab_fallback = True
            return router.policy.original_infer(owner, obs)
        return previous(owner, obs)

    router._drawer_pack_prompts = frozenset(prompts)
    router.infer = infer
