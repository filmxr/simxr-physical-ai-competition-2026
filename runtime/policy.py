"""Serve the seven lab policies through FLUX's Positronic interface."""
import json
from pathlib import Path

import cv2
import numpy as np

from flux3_serving import keys, server
from lab_camera_policy import stereo_point
from lab_skills import carry_and_close, handle_detections, move_policy, push, run_policy, execute
from pose_ik import joint_targets, panda_flange


ROOT = Path(__file__).parent
CALIBRATION = json.loads((ROOT / "calibration.json").read_text())
WRIST_SETTINGS = json.loads((ROOT / "astra63-wrist-drawer.json").read_text())
ROUTES = {
    "put the orange block on top of the green block": "stack",
    "move the yellow block forward": "yellow",
    "move the blue cup forward": "blue",
    "close the top drawer": "drawer",
    "put the cube in the drawer and close the drawer": "cube",
    "put the lego in the open drawer and then close the drawer": "lego",
    "pick up the toy and put it on the plate": "toy",
}
LOWER = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])
UPPER = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973])


def rgb(value):
    if isinstance(value, bytes):
        decoded = cv2.imdecode(np.frombuffer(value, np.uint8), cv2.IMREAD_COLOR)
        if decoded is None:
            raise ValueError("Invalid camera JPEG")
        value = cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)
    image = np.asarray(value)
    if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8:
        raise ValueError("Invalid RGB observation")
    return cv2.resize(image, (624, 352), interpolation=cv2.INTER_LINEAR)


class ObservationOperator:
    """Run one feedback action per incoming competition observation."""

    def __init__(self, calibration):
        self.base = np.array(calibration["arm_base"])
        self.tool = (np.linalg.inv(panda_flange(np.array(calibration["reference_joints"])))
                     @ np.linalg.inv(self.base) @ np.array(calibration["reference_site"]))
        self.fingers = np.asarray(calibration["finger_vertices"])
        self.closing_axis = calibration["closing_axis"]
        self.calibration = calibration["shoulders"]
        self.grip = 0.0
        self.done = False
        self.ik_fail_run = 0
        self.motion_started = False
        self.reverse_images = False

    def update(self, observation):
        self.q = np.asarray(observation[keys.JOINT_POSITION], dtype=float).reshape(7)
        if not np.all(np.isfinite(self.q)):
            raise ValueError("Non-finite proprioception")
        self.measured_grip = float(np.asarray(observation[keys.GRIPPER_POSITION]).reshape(-1)[0])
        if not np.isfinite(self.measured_grip):
            raise ValueError("Non-finite gripper measurement")
        self.shoulder_images = [rgb(observation[name]) for name in (keys.EXTERIOR, keys.EXTERIOR_2)]
        self.wrist_image = rgb(observation[keys.WRIST])

    @property
    def last_obs(self):
        images = self.shoulder_images[::-1] if self.reverse_images else self.shoulder_images
        return {**dict(zip(self.calibration, images)), "wrist_camera": self.wrist_image}

    def world_from_armbase(self):
        return self.base

    def site(self):
        return self.base @ panda_flange(self.q) @ self.tool

    def finger_bottom(self):
        site = self.site()
        return float(site[2, 3] + np.min(self.fingers @ site[2, :3]))

    def down_rotation(self, closing):
        z = np.array([0.0, 0.0, -1.0])
        line = np.array([closing[0], closing[1], 0.0])
        line /= np.linalg.norm(line)
        if self.closing_axis == 0:
            rotation = np.column_stack((line, np.cross(z, line), z))
        else:
            rotation = np.column_stack((np.cross(line, z), line, z))
        flipped = rotation @ np.diag([-1.0, -1.0, 1.0])
        current = self.site()[:3, :3]
        return rotation if np.trace(current.T @ rotation) >= np.trace(current.T @ flipped) else flipped

    def hold(self):
        return np.r_[self.q, self.grip].astype(np.float32)[None, :]

    def step(self, position, rotation):
        goal = np.eye(4)
        goal[:3, :3] = rotation
        goal[:3, 3] = position
        current = self.site()
        if np.linalg.norm(position - current[:3, 3]) > 0.008 or self.grip > 0.5:
            self.motion_started = True
        command = joint_targets(np.linalg.solve(self.base, goal), self.q, self.tool, LOWER, UPPER)
        if np.all(np.isfinite(command)):
            self.ik_fail_run = 0
            yield np.r_[command, self.grip].astype(np.float32)[None, :]
        else:
            self.ik_fail_run += 1
            yield self.hold()

    def go(self, position, rotation, tol=0.008, limit=120):
        for _ in range(limit):
            now = self.site()[:3, 3]
            remainder = position - now
            distance = np.linalg.norm(remainder)
            if distance < tol or self.ik_fail_run >= 8:
                break
            yield from self.step(now + remainder * min(1.0, 0.030 / distance), rotation)
        return float(np.linalg.norm(position - self.site()[:3, 3]))

    def wait(self, steps, rotation=None):
        pose = self.site()
        rotation = pose[:3, :3] if rotation is None else rotation
        for _ in range(steps):
            yield from self.step(pose[:3, 3], rotation)


def drawer_order(op, color):
    candidates = []
    for reverse in (False, True):
        op.reverse_images = reverse
        frames = op.last_obs
        matches = [match for name, cfg in op.calibration.items()
                   for match in handle_detections(frames[name], cfg)[0][:1]]
        if not matches:
            continue
        estimate = stereo_point(frames, op.calibration, color, z_min=0.744, z_max=0.825) if color else None
        score = min(match[0] for match in matches) + (4 if color and estimate is None else 0)
        candidates.append((score, reverse))
    op.reverse_images = min(candidates)[1] if candidates else False


def program(op, skill, calibration):
    shoulders = calibration["shoulders"]
    if skill == "stack":
        return run_policy(op, shoulders)
    if skill in {"yellow", "blue"}:
        return move_policy(op, shoulders, skill)
    if skill == "toy":
        return execute(op, shoulders, 1)
    color = {"cube": "red", "lego": "yellow"}.get(skill)
    drawer_order(op, color)
    if skill == "drawer":
        return push(op, shoulders, None, 1)
    mount = np.asarray(calibration["wrist_mount"]), calibration["wrist_fov"]
    return carry_and_close(op, shoulders, None, 1, mount, WRIST_SETTINGS, color)


original_infer = server.Flux3Session.infer


def infer(self, observation):
    prompt = " ".join(str(observation.get(keys.PROMPT, "")).lower().split()).rstrip(".!?")
    skill = ROUTES.get(prompt)
    if skill is None or getattr(self, "_lab_fallback", False):
        return original_infer(self, observation)
    op = getattr(self, "_lab_operator", None)
    if op is None:
        op = ObservationOperator(CALIBRATION[skill])
        self._lab_operator = op
        self._lab_program = None
    try:
        op.update(observation)
        if self._lab_program is None:
            self._lab_program = program(op, skill, CALIBRATION[skill])
        action = next(self._lab_program)
    except StopIteration:
        self._lab_fallback = not op.motion_started or getattr(op,'request_flux',False)
        if self._lab_fallback:
            return original_infer(self, observation)
        action = op.hold()
    except (ValueError, KeyError, cv2.error, np.linalg.LinAlgError) as error:
        print(f"Lab policy {skill}: {type(error).__name__}: {error}", flush=True)
        if not op.motion_started:
            self._lab_fallback = True
            return original_infer(self, observation)
        action = op.hold()
    self._queries += 1
    return {keys.ACTION: action}


server.Flux3Session.infer = infer

if __name__ == "__main__":
    server.main()
