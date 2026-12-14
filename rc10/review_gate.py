"""Private, explicitly bound RGB planners. No score, task index, or reset inputs."""
from importlib import import_module

import cv2
import numpy as np


def check_table(planner, prompt, ordered, info):
    if prompt != getattr(planner, "MUG", None) or "table" not in info.get("landmarks", {}):
        return
    # The same white mug occurs beside a large recycling bin. Confirm
    # exposed wood in both projections of the proposed landing patch.
    pixels = planner.project(np.array(info["landmarks"]["table"]))
    for rgb, (u, v) in zip(ordered, np.rint(pixels).astype(int), strict=True):
        patch = rgb[v-24:v+24, u-24:u+24]
        if patch.shape != (48,48,3):
            raise ValueError("Unseen table center")
        h, s, v = cv2.split(cv2.cvtColor(patch, cv2.COLOR_RGB2HSV))
        if np.mean((h > 6) & (h < 30) & (s > 35) & (v > 110)) < .80:
            raise ValueError("Table center obstructed")


def check_lab_start(skill, pair):
    # Both tabletop cameras are already decoded to the calibrated 624 x 352.
    for image in pair:
        h, s, v = cv2.split(cv2.cvtColor(image, cv2.COLOR_RGB2HSV))
        blue = ((h > 90) & (h < 138) & (s > 34) & (v > 30)).astype(np.uint8)
        if skill == "flip":
            # A blue book also produces a stereo blue point. Require a
            # compact upright cup silhouette at both magnifications.
            blobs = cv2.connectedComponentsWithStats(blue)[2][1:]
            candidates = [b for b in blobs if 15 <= b[2] <= 75 and 15 <= b[3] <= 80
                          and .55 < b[2]/b[3] < 1.65 and b[4] > .45*b[2]*b[3]]
            if len(candidates) != 1:
                raise ValueError("Unresolved cup outline")
        elif skill == "bin_left":
            # The single transparent bin fit can also see a lower box in
            # a stack. Veto a second rim above it or a blue cap inside it.
            above = image[125:174,310:474]
            edges = cv2.Canny(above,10,25)
            blobs = cv2.connectedComponentsWithStats(blue[175:315,245:505])[2][1:]
            if np.count_nonzero(edges) > 160 or any(b[4] >= 12 for b in blobs):
                raise ValueError("Box may be stacked or occupied")


class Planners:
    def __init__(self, router, selected):
        self.router = router
        self.entries = {}
        for module, instruction, tag in selected:
            text = router.normalize(instruction)
            planner = import_module(module)
            spec = router.ROUTES[text]
            if spec["prompt"] != instruction:
                raise ValueError("Inconsistent standard route")
            if text in self.entries and (not tag or planner is not self.entries[text][0]):
                raise ValueError("Conflicting planner")
            _, labels = self.entries.setdefault(text, (planner, set()))
            if tag:
                if planner.prompts[tag] != text or tag in labels:
                    raise ValueError("Unknown or duplicate visual route")
                labels.add(tag)
            elif spec["kind"] == "cube" and instruction not in planner.ROUTES:
                raise ValueError("Unknown tabletop prompt")

    def get(self, instruction, default):
        return self.entries.get(self.router.normalize(instruction), (default, None))[0]

    def tabletop(self, planner, prompt, ordered):
        info, path = planner.plan(prompt, ordered)
        if self.router.normalize(prompt) in self.entries:
            check_table(planner, prompt, ordered, info)
        return path

    def pick(self, session, planner, images):
        router = self.router
        prompt = session.spec["prompt"]
        _, labels = self.entries[router.normalize(prompt)]
        if labels:
            # Keep all visual competitors in the confidence test, even when
            # only one scene is enabled. Never reassign a declined sibling.
            scene = planner.route(images)
            if scene not in labels or scene != getattr(session, "_pick_scene", scene):
                raise ValueError("Missing or changed visual route")
            session._pick_scene = scene
        phases = planner.plan_prompt(prompt, images, router.panda_flange(session.q) @ router.PICK_TOOL)
        if labels:
            return planner.pick_steps(session, phases, router.PICK_TOOL, router.joint_row)
        return session.pick_steps(phases)


def install(router, standard, programs, sessions, instructions, checks):
    planners = Planners(router, standard)
    for name, enabled in programs:
        import_module(name).install(enabled)
        if "unstack_boxes" in enabled:
            import_module("lab_remaining_boxes").install()

    # Each lab package owns its stereo/home tests and motion state. A
    # positive Molmo match always stays with its own camera-guarded router.
    previous = router.infer
    bound = {}
    for name, enabled in sessions:
        plugin = import_module(name + ".rc7")
        run = plugin.bind(router, enabled=enabled)
        for instruction in enabled:
            text = router.normalize(instruction)
            if text in bound or text in router.ROUTES:
                raise ValueError("Conflicting lab adapter")
            bound[text] = run

    prompts = {router.normalize(prompt) for prompt in instructions}
    checks = {router.normalize(p): name for p, name in checks}
    keys = router.keys

    def fallback(owner, obs):
        owner._lab_fallback = True
        return router.policy.original_infer(owner, obs)

    def infer(owner, obs):
        if getattr(owner, "_lab_fallback", False):
            return router.policy.original_infer(owner, obs)
        text = router.normalize(obs.get(keys.PROMPT, ""))
        active = getattr(owner, "_review_instruction", None)
        if active is None and text not in prompts:
            return previous(owner, obs)
        if active is not None and text != active:
            return fallback(owner, obs)
        first = active is None
        if first and (getattr(owner, "_queries", 0) or any(
                getattr(owner, attr, None) is not None for attr in
                ("_standard", "_lab_operator", "_native_route", "_drawer_session"))):
            return fallback(owner, obs)
        try:
            q = np.asarray(obs[keys.JOINT_POSITION], dtype=float).reshape(7)
            if not np.isfinite(q).all():
                raise ValueError("Bad joint packet")
            if keys.GRIPPER_POSITION in obs:
                grip = np.asarray(obs[keys.GRIPPER_POSITION], dtype=float).reshape(-1)
                if grip.size != 1 or not np.isfinite(grip[0]):
                    raise ValueError("Invalid gripper")
            if text in checks and not getattr(getattr(owner, "_lab_operator", None), "motion_started", False):
                pair = [router.policy.rgb(obs[k]) for k in router.CAMERAS]
                room = router.lab_repair.recorded_room(pair)
                if room and room[0] == "molmo":
                    check_lab_start(checks[text], pair)
            if first:
                owner._review_instruction = text
                owner._review_run = previous
                if text in bound:
                    pair = [router.policy.rgb(obs[k]) for k in router.CAMERAS]
                    room = router.lab_repair.recorded_room(pair)
                    if not room or room[0] != "molmo":
                        # Only the selected plugin can positively identify
                        # these lab views. It refuses before returning a hold.
                        owner._review_run = bound[text]
            run = owner._review_run
        except router.RECOVERABLE + (IndexError,):
            return fallback(owner, obs)
        # Keep model failures outside this wrapper's camera error handling.
        return run(owner, obs)

    router.infer = infer
    return planners
