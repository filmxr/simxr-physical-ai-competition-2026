"""Place the mug while its initial handle grip is still secure."""
import numpy as np
from scipy.spatial.transform import Rotation

from .visual_rim_trim_gate import Controller as RecoveryController


class Controller(RecoveryController):
    def __init__(self, reference):
        super().__init__(reference)
        self.held_frames = []
        self.empty_frames = 0

    def _placement_window(self):
        if self.state != "replay" or self.index >= len(self.schedule):
            return False
        frame = self.schedule[self.index][0]
        return 249 <= frame <= 326 and self.attempt == 0

    def needs_rim(self):
        return super().needs_rim() or self._placement_window() or self.state in (
            "place_with_grip", "confirm_held_placement")

    def _choose_held_placement(self, hand, rim):
        axis = rim["axis"]
        if not .67 < axis[2] < .93 or self.start_mug is None:
            return False
        center = rim["center"] - .040 * axis
        if not (.30 < center[0] < .55 and abs(center[1]) < .16 and .083 < center[2] < .155):
            return False
        # A small tilt keeps the side-mounted wrist above the table as the
        # mug reaches its bottom edge. The base then settles unsupported.
        residual = .137
        table = self.anchor_mug[2] - .0407
        grounded_z = table + .0407 * np.cos(residual) + .043 * np.sin(residual)
        end = np.r_[self.start_mug[:2], grounded_z + .005]
        if any(np.linalg.norm(end[:2] - other[:2]) < .102 for other in self.white_obstacles):
            return False
        up = np.array([0., 0., 1.])
        normal = np.cross(axis, up)
        angle = float(np.arccos(np.clip(axis[2], -1, 1))) - residual
        if angle <= .07:
            return False
        normal /= np.linalg.norm(normal)
        # Move the held cup into visible free table space before rotating.
        neighbors = np.asarray(self.white_obstacles, dtype=float).reshape(-1, 3)
        options = [center[:2] + offset for offset in ((-.045, .058), (-.049, .029), (-.018, .071))]
        area = []
        for point in options:
            if not (.30 < point[0] < .51 and .015 < point[1] < .149):
                continue
            distance = (np.min(np.linalg.norm(neighbors[:, :2] - point, axis=1))
                        if len(neighbors) else 0.)
            if distance >= .111:
                area.append((distance, point))
        elevated = center.copy()
        if area:
            elevated[:2] = max(area, key=lambda a: a[0])[1]
        else:
            return False
        # The tilted cup can still roll toward the handle as the open
        # fingers withdraw. Keep part of the lateral clearance for that
        # roll, limited to less than one cup radius.
        offset = elevated[:2] - end[:2]
        landing = end[:2] + offset * min(.6, .035 / max(np.linalg.norm(offset), 1e-8))
        if np.min(np.linalg.norm(neighbors[:, :2] - landing, axis=1)) >= .111:
            end[:2] = landing
        elevated[2] = max(center[2] + .066, end[2] + .074)
        raise_wrist = hand.copy()
        raise_wrist[:3] += elevated - center
        arm = self._rotation(hand)
        high_wrist = hand.copy()
        high_wrist[2] = raise_wrist[2]
        path = self._segment(hand, high_wrist, speed=.007)
        path += self._segment(high_wrist, raise_wrist, speed=.007)
        for theta in np.linspace(0., angle, max(10, int(np.ceil(angle / .018))) + 1)[1:]:
            turn = Rotation.from_rotvec(normal * theta)
            pose = self._pack(elevated + turn.apply(hand[:3] - center), turn * arm)
            path.append(pose)
        upright = path[-1].copy()
        above = upright.copy()
        above[:2] += end[:2] - elevated[:2]
        placed = above.copy()
        placed[2] += end[2] - elevated[2]
        drop_for_clearance = max(0., .168 - placed[2])
        if drop_for_clearance > .012:
            return False
        placed[2] += drop_for_clearance
        path += self._segment(upright, above, speed=.009)
        path += self._segment(above, placed, speed=.006)
        if len(path) + 60 >= self.BUDGET - self.tick:
            return False
        if not all(.21 <= p[0] <= .73 and abs(p[1]) < .29 and .166 < p[2] < .50 for p in path):
            return False
        self.empty_frames = 0
        self._set_path(path, "place_with_grip")
        self.place_destination = end
        return True

    def action(self, eef, mug, grip, fresh=True, confidence=0.0):
        hand = self._pose(eef)
        if (fresh and hand is not None and self._placement_window()
                and self.BUDGET - self.tick >= 145):
            if (self.rim is not None and self.tick - self.rim_tick <= 4
                    and .76 < grip < .946):
                axis = self.rim["axis"]
                center = self.rim["center"] - .040 * axis
                relative = self._rotation(hand).inv().apply(center - hand[:3])
                self.held_frames = (self.held_frames + [relative])[-3:]
                if (len(self.held_frames) == 3 and
                        np.linalg.norm(np.ptp(self.held_frames, axis=0)) < .016):
                    self._choose_held_placement(hand, self.rim)
            else:
                self.held_frames.clear()

        if hand is not None and self.state in ("place_with_grip", "confirm_held_placement"):
            if fresh:
                self.empty_frames = self.empty_frames + 1 if grip >= .985 else 0
            if self.empty_frames >= 3:
                self.late_slip = True
                self._begin_settle(hand, retry=True)
            elif self.state == "place_with_grip":
                target = self._next_path()
                if target is not None:
                    self.tick += 1
                    return self._send(target, 1., "Place before slip: lift and turn away from neighbors")
                self.counter = 0
                self.state = "confirm_held_placement"
            if self.state == "confirm_held_placement":
                self.counter += 1
                observation_ok = bool(
                    self.rim is not None and self.tick - self.rim_tick <= 5
                    and self.rim["axis"][2] >= .984
                    and np.linalg.norm(self.rim["center"][:2] - self.place_destination[:2]) < .033
                )
                if self.counter >= 16 or (self.counter >= 6 and observation_ok):
                    self._begin_settle(self.last)
                else:
                    self.tick += 1
                    return self._send(self.last, 1., "Place before slip: confirm upright at the table")
        return super().action(eef, mug, grip, fresh=fresh, confidence=confidence)
