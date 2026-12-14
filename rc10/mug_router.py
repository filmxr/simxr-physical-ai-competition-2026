"""RC7 mug replies with visual handle alignment and early separation checks."""
from pathlib import Path
import json

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

import sprint
from flux3_serving import keys, server
from mug.held_placement_clear_area import Controller as PlacementController
from mug.pose_ik import joint_targets, panda_flange
from mug.vision import OrderedViews, Vision
from mug.white_mug_obstacle import observe as observe_white
from mug.wrist_rim_observer import _SHOULDERS, _wrist, observe as observe_rim


PROMPT = "put the red mug upright so that the opening is facing upwards"
ROOT = Path(__file__).parent / "mug"
TOOL = np.array([[0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 1, .0182], [0, 0, 0, 1]], dtype=float)
LOW = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -.0175, -2.8973])
HIGH = np.array([2.8973, 1.7628, 2.8973, -.0698, 2.8973, 3.7525, 2.8973])

reference = json.loads((ROOT / "trace02.json").read_bytes())
vision = Vision(ROOT / "vision.npz")
lab_infer = server.Flux3Session.infer


def camera(image):
    if isinstance(image, bytes):
        image = cv2.imdecode(np.frombuffer(image, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Invalid JPEG camera observation")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8 or not image.size:
        raise ValueError("Expected a nonempty uint8 RGB camera observation")
    if image.shape == (720, 1280, 3):
        return image
    return cv2.resize(image, (1280, 720), interpolation=cv2.INTER_LINEAR)


def optional_wrist(image):
    if image is None:
        return None
    try:
        return camera(image)
    except (ValueError, cv2.error):
        # The rim observer also supports the two calibrated shoulder views.
        return None


def hand_pose(joints):
    tool = panda_flange(joints) @ TOOL
    rotation = Rotation.from_matrix(tool[:3, :3])
    return np.r_[tool[:3, 3], rotation.as_quat(scalar_first=True)]


def red_mask(h, s, v):
    return (((h <= 4) | (h >= 171)) & (s > 95) & (v > 45)).astype(np.uint8)


def on_plane(camera_model, uv, z):
    origin, axes, focal = camera_model
    ray = axes @ [(uv[0] - 639.5) / focal, (359.5 - uv[1]) / focal, -1.]
    if ray[2] >= -.25:
        raise ValueError("Mug view does not face the table")
    return origin[:2] + ray[:2] * ((z - origin[2]) / ray[2])


def foot_marker(rgb, wrist=False, near=None):
    """Find a single light disc surrounded by the inverted red foot."""
    h, s, v = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
    red = red_mask(h, s, v)
    bright = ((s < 115) & (v > 130)).astype(np.uint8)
    _, _, stats, centers = cv2.connectedComponentsWithStats(bright)
    lo, hi, radius = (170, 950, 32) if wrist else (10, 105, 11)
    hits = []
    for (x, y, w, height, area), uv in zip(stats[1:], centers[1:]):
        if not (lo <= area <= hi and .65 < w / height < 2.8):
            continue
        if near is not None and np.linalg.norm(uv - near) > 62:
            continue
        u, v = np.rint(uv).astype(int)
        patch = red[v-radius:v+radius+1, u-radius:u+radius+1]
        if patch.shape == (2*radius+1,)*2 and patch.mean() > .64:
            hits.append(uv)
    if len(hits) != 1:
        raise ValueError("Missing or ambiguous inverted red mug")
    return hits[0], red


def initial_alignment(ordered, wrist, hand):
    # Back-project the small foot disc from both shoulders. Its height is
    # the table plus the inverted cup height, not the pose of a live object.
    # Restrict the search to the calibrated table crops. Red lettering on
    # the nearby bowl also contains small bright spots.
    feet = [on_plane(cam, foot_marker(rgb, near=region)[0], .131)
            for cam, rgb, region in zip(_SHOULDERS, ordered, ((750, 385), (490, 380)))]
    if np.linalg.norm(feet[0] - feet[1]) > .012:
        raise ValueError("Inconsistent mug locations in shoulder views")
    center = np.mean(feet, axis=0)
    if wrist is None:
        return center, None
    marker, red = foot_marker(wrist, wrist=True)
    model = _wrist(hand)
    foot = on_plane(model, marker, .131)
    if np.linalg.norm(foot - center) > .015:
        raise ValueError("Inconsistent wrist and shoulder views")
    # The handle tip projects past the body in the clear overhead view.
    # Take the median of several narrow cross sections to suppress JPEG edges.
    u, v = np.rint(marker).astype(int)
    if not (160 < u < 1120 and 190 < v < 600):
        raise ValueError("Red foot outside the overhead view")
    roi = red[v-180:v-110, u-120:u+121]
    widths = roi.sum(axis=1)
    narrow = np.flatnonzero((widths >= 18) & (widths <= 49))[:12]
    if len(narrow) < 6:
        raise ValueError("No visible narrow handle tip")
    xs = [np.flatnonzero(roi[i]).mean() for i in narrow]
    tip = on_plane(model, [u-120+np.median(xs), v-180+np.median(narrow)], .096)
    direction = foot - tip
    # The handle is offset laterally by about 3 mm from the foot axis.
    yaw = np.arctan2(direction[1], direction[0]) - .043
    if not (.057 < np.linalg.norm(direction) < .083 and abs(yaw) < .42):
        raise ValueError("Unsupported handle orientation")
    return center, float(yaw)


def separate_in_wrist(wrist):
    """A red body remains visible away from the closed fingers."""
    if wrist is None:
        return False
    red = red_mask(*cv2.split(cv2.cvtColor(wrist, cv2.COLOR_RGB2HSV)))
    if red[430:600, 710:850].sum() > 140:
        return False
    _, _, stats, centers = cv2.connectedComponentsWithStats(red)
    return any(18000 < area < 105000 and w > 150 and h > 140
               and 210 < cx < 1080 and 160 < cy < 575 and abs(cx - 780) > 185
               for (_, _, w, h, area), (cx, cy) in zip(stats[1:], centers[1:]))


class Controller(PlacementController):
    def __init__(self, reference):
        super().__init__(reference)
        self.alignments = []
        self.detached_views = 0

    def observe_alignment(self, ordered, wrist, hand):
        # The first camera sample can predate the final reset placement.
        # Keep distinct replies only. A clearance hold provides two more
        # views while the arm is high and the handle remains visible.
        if self.attempt or self.state not in ("start", "clearance", "observe"):
            return
        alignment = initial_alignment(ordered, wrist, hand)
        self.alignments = (self.alignments + [alignment])[-3:]

    @staticmethod
    def _agree(a, b):
        if np.linalg.norm(a[0] - b[0]) > .004:
            return False
        return a[1] is None or b[1] is None or abs(a[1]-b[1]) <= .06

    def _estimate_transform(self):
        if not super()._estimate_transform():
            return False
        if self.attempt:
            return True
        if len(self.alignments) < 2 or not self._agree(*self.alignments[-2:]):
            raise ValueError("Unstable mug before descent")
        first, current = self.alignments[0], self.alignments[-1]
        stable = all(self._agree(first, a) for a in self.alignments[1:])
        foot, heading = first if stable else current
        old = self.transform_rot.as_rotvec()[2]
        if heading is None:
            heading = old
        if abs(heading - old) > .26:
            raise ValueError("Handle and silhouette disagree")
        # Keep the existing handle path. Register its pinch 64 mm out from
        # the foot center so the pads seat inside the outer curve.
        rot = Rotation.from_rotvec([0., 0., heading])
        origin = foot - rot.apply([.010, 0., 0.])[:2]
        gap = np.linalg.norm(origin - self.start_mug[:2])
        if gap > .016:
            raise ValueError("Mug center outside registration tolerance")
        drift = np.linalg.norm(first[0] - current[0])
        print(f"PHAIL red mug alignment: drift_mm={drift*1000:.2f} "
              f"gap_mm={gap*1000:.2f} refreshed={not stable} "
              f"heading_deg={np.rad2deg(heading):.2f}", flush=True)
        self.transform_rot = rot
        self.transform_origin[:2] = origin
        self.start_mug[:2] = origin
        return True

    def check_early_loss(self, hand, grip, wrist):
        # Only count actual camera replies. A closed hand may still have the
        # handle hooked, even for many seconds. Require visible separation.
        if (self.state != "replay" or self.attempt or not self.saw_hold or
                self.index >= len(self.schedule) or
                not self.SLOW_LIFT_END < self.schedule[self.index][0] < 219):
            return
        detached = grip >= .985 and self.last_grip > .9 and separate_in_wrist(wrist)
        self.detached_views = self.detached_views + 1 if detached else 0
        if self.detached_views == 2:
            # Stop the empty carry and use the existing release, clearance
            # and camera-gated rim scan. Never reach for a guessed location.
            self.late_slip = True
            self._begin_settle(hand, retry=True)
            print("PHAIL red mug phase: Early separation confirmed", flush=True)


class MugSession:
    MAX_ROWS = 32

    def __init__(self):
        self.controller = Controller(reference)
        self.views = OrderedViews(vision)
        self.phase = None

    @staticmethod
    def _need_observation(control, count, grip):
        # A reply boundary holds the last joint target until the next reply.
        # Prefer the stationary pinch, the low pivot and supported roll over
        # pausing halfway through the lift, or repeatedly under load.
        state = control.state
        if state == "replay":
            if control.index >= len(control.schedule):
                return True
            frame = control.schedule[control.index - 1][0]
            following = control.schedule[control.index][0]
            if frame < 249 <= following:
                return True
            if control._placement_window() or control.loss_evidence:
                # Three independent wrist fits are needed to commit to a turn.
                return count >= 3
            if frame > control.SLOW_LIFT_END and grip >= .975:
                return count >= 3
            return (frame == control.PINCH and control.schedule[control.index - 2][0] != frame
                    or frame in (156, 188, 218))
        if state in ("approach", "place_with_grip", "withdraw", "rim_approach",
                     "rim_descend", "rim_scan", "trim_move", "trim_leave"):
            if state == "place_with_grip" and control.empty_frames:
                return count >= 3
            return control.path_index >= len(control.path)
        if state in ("settle", "release", "done"):
            return False
        # Preserve the three-row sampling interval for acquisition, release
        # confirmation and the visual recovery checks.
        return count >= 3

    def infer(self, observation):
        prompt = " ".join(str(observation.get(keys.PROMPT, "")).lower().split()).rstrip(".!?")
        if prompt != PROMPT:
            raise ValueError("Unsupported mug instruction")
        shoulders = [camera(observation[key]) for key in (keys.EXTERIOR, keys.EXTERIOR_2)]
        control = self.controller
        inspecting = control.late_slip and control.state in ("retry_check", "partial_check", "partial_finish")
        mug, confidence = self.views.observe(shoulders, recovery=inspecting)
        q = np.asarray(observation[keys.JOINT_POSITION], dtype=float).reshape(7).copy()
        grip = float(np.asarray(observation[keys.GRIPPER_POSITION]).reshape(-1)[0])
        if self.views.reverse is None or not np.isfinite(q).all() or not 0 <= grip <= 1.001:
            raise ValueError("Invalid mug views or robot observation")
        ordered = shoulders[::-1] if self.views.reverse else shoulders
        wrist_rgb = optional_wrist(observation.get(keys.WRIST))
        hand = hand_pose(q)
        control.observe_alignment(ordered, wrist_rgb, hand)
        control.check_early_loss(hand, grip, wrist_rgb)
        if control.needs_rim():
            rim = observe_rim(ordered, wrist_rgb, hand_pose(q))
            control.set_rim(rim, observe_white(ordered, rim))
        actions = []
        for tick in range(self.MAX_ROWS):
            pose, jaw, phase = control.action(hand_pose(q), mug, grip, fresh=tick == 0,
                                              confidence=confidence)
            if phase != self.phase:
                print(f"PHAIL red mug phase: {phase}", flush=True)
                self.phase = phase
            target = np.eye(4)
            target[:3, 3] = pose[:3]
            target[:3, :3] = Rotation.from_quat(pose[3:], scalar_first=True).as_matrix()
            goal = joint_targets(target, q, TOOL, np.minimum(LOW, q), np.maximum(HIGH, q))
            actions.append(np.r_[goal, jaw])
            q += .55 * (goal - q)
            if self._need_observation(control, len(actions), grip):
                break
        return np.asarray(actions, np.float32)


def infer(self, observation):
    prompt = " ".join(str(observation.get(keys.PROMPT, "")).lower().split()).rstrip(".!?")
    if prompt != PROMPT:
        return lab_infer(self, observation)
    if not hasattr(self, "_astra_red_mug"):
        self._astra_red_mug = MugSession()
        print("PHAIL lab route selected: red_mug", flush=True)
    actions = self._astra_red_mug.infer(observation)
    self._queries += 1
    return {keys.ACTION: actions}


if __name__ == "__main__":
    server.Flux3Session.infer = infer
    sprint.expanded.core.server.main()
