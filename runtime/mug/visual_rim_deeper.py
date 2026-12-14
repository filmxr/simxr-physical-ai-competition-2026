"""Regrasp an exposed red mug lip using stereo and wrist RGB."""
import numpy as np
from scipy.spatial.transform import Rotation

from .controller import Controller as ReplayController
from .white_mug_obstacle import approach as white_clearance
from .wrist_rim_observer import _wrist as wrist_geometry


class Controller(ReplayController):
    TIP_DISTANCE = .143

    def __init__(self, reference):
        super().__init__(reference)
        self.rim = None
        self.rim_tick = -100
        self.rim_checks = []
        self.rim_target = None
        self.rim_initial = None
        self.rim_close_observations = []
        self.rim_progress = 0
        self.scan_issued = False
        self.white_obstacles = []
        self.rim_view_adjusted = False

    def set_rim(self, rim, obstacles=None):
        if rim.get("confidence", 0.) >= .62:
            self.rim = rim
            self.rim_tick = self.tick
            self.rim_checks = (self.rim_checks + [(self.tick, rim["center"].copy(), rim["axis"].copy())])[-5:]
        if obstacles is not None and not obstacles.get("reason"):
            self.white_obstacles = [item["center"] for item in obstacles["obstacles"]
                                    if item["confidence"] > .30]

    def _rim_is_steady(self):
        recent = [row for row in self.rim_checks if self.tick - row[0] <= 15]
        if len(recent) < 3:
            return False
        centers = np.array([row[1] for row in recent])
        axes = np.array([row[2] for row in recent])
        return (np.linalg.norm(np.ptp(centers, axis=0)) < .018
                and np.linalg.norm(np.ptp(axes, axis=0)) < .25)

    def needs_rim(self):
        return ((self.late_slip and self.state == "retry_check")
                or self.state in ("rim_scan", "rim_acquire", "rim_view", "rim_place"))

    def _anchor_rim(self, hand, rim):
        down = np.array([0., 0., -1.])
        direction = rim["radial"].copy()
        direction[2] = 0.
        direction /= np.linalg.norm(direction)
        matrix = np.column_stack((direction, np.cross(down, direction), down))
        hand_axes = self._rotation(hand).as_matrix()
        poses = matrix, matrix @ np.diag([-1., -1., 1.])
        aligned = max(poses, key=lambda a: np.trace(hand_axes.T @ a))
        pinch = rim["rim_point"] + .0015 * rim["radial"] - .004 * rim["axis"]
        target = self._pack(pinch - self.TIP_DISTANCE * down,
                            Rotation.from_matrix(aligned))
        if not (.22 < target[0] < .72 and abs(target[1]) < .31 and .185 < target[2] < .38):
            return None
        return target

    def _partial_retry(self, hand, _sample):
        # The independent rim observation also determines which side is exposed.
        if self.rim is None or not self._rim_is_steady() or self.tick - self.rim_tick > 12:
            return False
        if not (.68 < self.rim["axis"][2] < .996) or self.BUDGET - self.tick < 145:
            return False
        grasp = self._anchor_rim(hand, self.rim)
        if grasp is None:
            return False
        retreat = self._rotation(grasp).apply([0., 0., -.051])
        pregrasp = grasp.copy()
        pregrasp[:3] += retreat
        raised = hand.copy()
        raised[2] = max(hand[2], pregrasp[2] + .025)
        above = pregrasp.copy()
        above[2] = raised[2]
        path = self._segment(hand, raised, speed=.017)
        path += self._segment(raised, above, speed=.017)
        path += self._segment(above, pregrasp, speed=.009)
        if len(path) + 108 >= self.BUDGET - self.tick:
            return False
        self.attempt += 1
        self.rim_initial = self.rim
        self.rim_target = grasp
        self._set_path(path, "rim_approach")
        return True

    def _scan_from_above(self, hand, sample):
        if sample is None or self.BUDGET - self.tick < 176:
            return False
        if not (.30 < sample[0] < .67 and abs(sample[1]) < .27 and .06 < sample[2] < .16):
            return False
        target = self._pose(self.ref[0]["eef"])
        target[:3] = 0.
        offset, camera_axes, _ = wrist_geometry(target)
        ray = -camera_axes[:, 2]
        if ray[2] > -.45:
            return False
        altitude = min(.49, max(.42, hand[2]))
        center = sample[:3] + [0., 0., .034]
        depth = (altitude + offset[2] - center[2]) / -ray[2]
        target[:3] = center - depth * ray - offset
        if not (.22 < target[0] < .69 and abs(target[1]) < .32):
            return False
        raised = hand.copy()
        raised[2] = max(hand[2], target[2])
        self.scan_issued = True
        self._set_path(self._segment(hand, raised, speed=.017)
                       + self._segment(raised, target, speed=.016), "rim_scan")
        return True

    def _placement_path(self, hand):
        rim = self.rim_initial
        axis = rim["axis"]
        up = np.array([0., 0., 1.])
        corrected = np.cross(axis, up)
        angle = float(np.arccos(np.clip(axis[2], -1, 1)))
        if np.linalg.norm(corrected) < 1e-5:
            return False
        unit = corrected / np.linalg.norm(corrected)
        lean = np.r_[axis[:2] / np.linalg.norm(axis[:2]), 0.]
        radial = lean - (lean @ axis) * axis
        radial /= np.linalg.norm(radial)
        # Keep the bottom edge supported. A 50 mm lift loosened the rim pinch
        # on the bench, even though the same geometry established contact.
        pivot = rim["center"] - .080 * axis + .036 * radial
        initial_rotation = self._rotation(hand)
        object_center = rim["center"] - .040 * axis
        shift = np.array([0., 0., .013])
        if self.white_obstacles:
            away = object_center[:2] - self.white_obstacles[0][:2]
            distance = np.linalg.norm(away)
            if distance > .025:
                away /= distance
                # A shallow diagonal toward the robot clears the tabletop.
                # Preserve a component away from the adjacent mug.
                side = np.array([-away[1], away[0]])
                if side[0] > 0.:
                    side = -side
                shift[:2] = .009 * away + .008 * side
        raised = hand.copy()
        raised[2] += shift[2]
        lifted = hand.copy()
        lifted[:3] += shift
        path = self._segment(hand, raised, speed=.006, minimum=4)
        path += self._segment(raised, lifted, speed=.007, minimum=4)
        object_centers = [object_center, object_center + [0., 0., shift[2]], object_center + shift]
        steps = max(10, int(np.ceil(angle / .024)))
        for theta in np.linspace(0, angle, steps + 1)[1:]:
            turn = Rotation.from_rotvec(unit * theta)
            correction = shift.copy()
            correction[2] *= 1. - .82 * theta / angle
            point = pivot + turn.apply(hand[:3] - pivot) + correction
            path.append(self._pack(point, turn * initial_rotation))
            object_centers.append(pivot + turn.apply(object_center - pivot) + correction)
        for white_center in self.white_obstacles:
            clear = white_clearance(object_centers, white_center, tolerance=.004)
            if clear["toward"] and clear["minimum_xy"] < .096:
                return False
        path.extend([path[-1].copy()] * 6)
        good = all(.21 < p[0] < .74 and abs(p[1]) < .33 and .185 < p[2] < .50 for p in path)
        if not good or len(path) + 37 >= self.BUDGET - self.tick:
            return False
        self.rim_progress = 0
        self._set_path(path, "rim_place")
        return True

    def _step_rim(self, hand, grip, fresh):
        if self.state == "rim_scan":
            target = self._next_path()
            if target is not None:
                return self._send(target, 0., "Rim scan: raise and center wrist camera")
            self.state = "rim_acquire"
            self.counter = 0

        if self.state == "rim_acquire":
            self.counter += 1
            if self._rim_is_steady() and self._partial_retry(hand, None):
                return self._send(self._next_path(), 0., "Rim regrasp: approach opening")
            if self.counter <= 25:
                return self._send(self.last, 0., "Rim scan: resolve lip from above")
            self.state = "done"
            return self._send(self.last, 0., "Rim scan: insufficient reliable views")

        if self.state == "rim_approach":
            target = self._next_path()
            if target is not None:
                return self._send(target, 0., "Rim regrasp: approach opening")
            self.state = "rim_view"
            self.counter = 0

        if self.state == "rim_view":
            self.counter += 1
            if (self.counter < 8 and
                    (not fresh or self.tick - self.rim_tick > 4
                     or np.linalg.norm(hand[:3] - self.last[:3]) > .016)):
                return self._send(self.last, 0., "Rim regrasp: verify pregrasp pose")
            rim = self.rim
            old = self.rim_initial
            if (rim is None or self.tick - self.rim_tick > 12
                    or np.linalg.norm(rim["center"] - old["center"]) > .024
                    or rim["axis"] @ old["axis"] < .94):
                self._begin_withdraw(hand)
                return self._send(hand, 0., "Rim regrasp: opening moved or obscured")
            if np.linalg.norm(rim["rim_point"] - old["rim_point"]) > .022:
                alternate = self._anchor_rim(hand, rim)
                if self.rim_view_adjusted or alternate is None:
                    self._begin_withdraw(hand)
                    return self._send(hand, 0., "Rim regrasp: lip segment changed twice")
                alternate[2] = max(hand[2], alternate[2] + .056)
                self.rim_initial = rim
                self.rim_view_adjusted = True
                self._set_path(self._segment(hand, alternate, speed=.009), "rim_approach")
                return self._send(self._next_path(), 0., "Rim regrasp: realign above visible lip")
            grasp = self._anchor_rim(hand, rim)
            if grasp is None:
                self._begin_withdraw(hand)
                return self._send(hand, 0., "Rim regrasp: target out of reach")
            self.rim_initial = rim
            self.rim_target = grasp
            path = self._segment(hand, grasp, speed=.006)
            self._set_path(path, "rim_descend")

        if self.state == "rim_descend":
            target = self._next_path()
            if target is not None:
                return self._send(target, 0., "Rim regrasp: align open fingers")
            self.state = "rim_close"
            self.counter = 0
            self.rim_close_observations.clear()

        if self.state == "rim_close":
            self.counter += 1
            if fresh:
                self.rim_close_observations = (self.rim_close_observations + [grip])[-5:]
            measured = self.rim_close_observations[-2:]
            if len(measured) >= 2 and all(.76 < g < .965 for g in measured):
                if self._placement_path(hand):
                    return self._send(self._next_path(), 1., "Rim regrasp: lift slightly clear of the white mug")
            if self.counter <= 14:
                return self._send(self.rim_target, 1., "Rim regrasp: close and verify grip")
            self._begin_withdraw(hand)
            return self._send(hand, 0., "Rim regrasp: no stable closure")

        if self.state == "rim_place":
            if fresh:
                self.rim_progress = self.rim_progress + 1 if grip >= .985 else 0
            if self.rim_progress >= 3:
                self._begin_withdraw(hand)
                return self._send(hand, 0., "Rim regrasp: retention lost")
            target = self._next_path()
            if target is not None:
                return self._send(target, 1., "Rim regrasp: make a short supported roll")
            self._begin_settle(self.last)
            return self._send(self.last, 1., "Rim regrasp: settle before release")

        return self._send(self.last, 0., "Hold clear")

    def action(self, eef, mug, grip, fresh=True, confidence=0.0):
        hand = self._pose(eef)
        if self.state == "retry_check" and self.late_slip and not self.attempt and hand is not None:
            if fresh and self._rim_is_steady():
                if self.rim["axis"][2] >= .996:
                    self.state = "done"
                    self.tick += 1
                    return self._send(hand, 0., "Rim scan: opening is already upright")
                self._partial_retry(hand, mug)
            if (self.state == "retry_check" and fresh and self.counter >= 16
                    and not self.scan_issued):
                prior = self._valid_mug(mug) if confidence < 8.5 else None
                if self.rim is not None and self.tick - self.rim_tick <= 15:
                    prior = (self.rim["center"] - .040 * self.rim["axis"]).copy()
                self._scan_from_above(hand, prior)
            if self.state == "retry_check":
                self.tick += 1
                self.counter += 1
                if self.counter >= 27 or self.tick >= self.BUDGET - 115:
                    self.state = "done"
                    return self._send(hand, 0., "Rim scan: no reliable recovery target")
                return self._send(self.last if self.last is not None else hand, 0.,
                                  "Rim scan: verify opening pose before approaching")
        if not self.state.startswith("rim_"):
            return super().action(eef, mug, grip, fresh=fresh, confidence=confidence)
        self.tick += 1
        if hand is None:
            return self._send(self.last, self.last_grip, "Rim regrasp: wait for hand")
        return self._step_rim(hand, float(grip), fresh)
