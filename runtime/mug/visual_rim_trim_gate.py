"""Finish a small remaining tilt after a camera-guided lip grasp."""
import numpy as np
from scipy.spatial.transform import Rotation

from .visual_rim_deeper import Controller as RimController
from .white_mug_obstacle import approach as white_clearance


class Controller(RimController):
    def __init__(self, reference):
        super().__init__(reference)
        self.finish_attempted = False
        self.finish_tick = 0

    def needs_rim(self):
        return super().needs_rim() or self.state in ("trim_observe", "trim_move", "trim_push")

    def _plan_finish(self, hand, rim):
        axis = rim["axis"]
        lean = np.linalg.norm(axis[:2])
        if lean < .075 or lean > .59:
            return False
        center = rim["center"]
        along = np.r_[axis[:2] / lean, 0.]
        down = np.array([0., 0., -1.])
        paths = []
        for angle in (0., -35., 35., -60., 60.):
            side = Rotation.from_euler("z", angle, degrees=True).apply(along)
            radius = side - (side @ axis) * axis
            radius /= np.linalg.norm(radius)
            contact_point = center - .015 * axis + .042 * radius
            contact_point[2] += .148
            contact_point += .042 * side
            end = contact_point - .064 * side
            distances = [white_clearance([contact_point, end], w)["minimum_xy"]
                         for w in self.white_obstacles]
            if distances and min(distances) < .073:
                continue
            jaw = np.cross(down, side)
            frame = np.column_stack((jaw, np.cross(down, jaw), down))
            if np.trace(self._rotation(hand).as_matrix().T @ frame) < 0:
                frame = frame @ np.diag([-1., -1., 1.])
            goal = self._pack(contact_point, Rotation.from_matrix(frame))
            quality = (min(distances, default=.19), -abs(angle))
            if not (.22 < goal[0] < .70 and abs(goal[1]) < .29 and .241 < goal[2] < .36):
                continue
            paths.append((quality, goal, side))
        if not paths:
            return False
        # Favor leverage along the lean if it already leaves room around
        # the white cup. Use greater clearance as the tie-breaker.
        _, chosen, side = max(paths, key=lambda a: (a[0][0] >= .094, a[0][1], a[0][0]))
        high = hand.copy()
        high[2] = max(hand[2], chosen[2] + .063)
        above = chosen.copy()
        above[2] = high[2]
        route = self._segment(hand, high, speed=.016)
        route += self._segment(high, above, speed=.014)
        route += self._segment(above, chosen, speed=.009)
        if len(route) + 52 >= self.BUDGET - self.tick:
            return False
        self.trim_start = chosen
        self.trim_origin = center.copy()
        self.trim_up = float(axis[2])
        self.trim_side = side
        self.trim_steps = 0
        self.trim_missing = 0
        self._set_path(route, "trim_move")
        return True

    def _step_finish(self, hand, fresh):
        self.tick += 1
        if self.state == "trim_observe":
            self.finish_tick += 1
            if (fresh and self._rim_is_steady() and self.rim is not None
                    and self._plan_finish(hand, self.rim)):
                return self._send(self._next_path(), 1., "Rim regrasp: approach for final upright correction")
            if self.finish_tick < 21:
                return self._send(self.last, 0., "Rim regrasp: check the remaining tilt")
            self.state = "done"
            return self._send(self.last, 0., "Rim regrasp: no clear finishing approach")

        if self.state == "trim_move":
            target = self._next_path()
            if target is not None:
                return self._send(target, 1., "Rim regrasp: approach for final upright correction")
            self.state = "trim_push"

        if self.state == "trim_push":
            if fresh:
                rim = self.rim if self.tick - self.rim_tick <= 4 else None
                if rim is not None:
                    self.trim_missing = 0
                    up = rim["axis"][2]
                    traveled = np.linalg.norm(rim["center"][:2] - self.trim_origin[:2])
                else:
                    self.trim_missing += 1
                    up = self.trim_up
                    traveled = 0.
                if (up >= .997 or up < self.trim_up - .075 or traveled > .022
                        or self.trim_missing > 4 or self.trim_steps >= 26
                        or np.linalg.norm(hand[:3] - self.last[:3]) > .030
                        or self.tick >= self.BUDGET - 24):
                    out = hand.copy()
                    out[:3] += .035 * self.trim_side
                    lifted = out.copy()
                    lifted[2] += .060
                    self._set_path(self._segment(hand, out, speed=.010)
                                   + self._segment(out, lifted, speed=.012), "trim_leave")
                elif self.trim_missing == 0:
                    self.trim_steps += 1
            if self.state == "trim_push":
                cmd = self.trim_start.copy()
                cmd[:3] -= (.0025 * self.trim_steps) * self.trim_side
                return self._send(cmd, 1., "Rim regrasp: correct the last few degrees")

        target = self._next_path()
        if target is not None:
            return self._send(target, 1., "Rim regrasp: withdraw after upright correction")
        self.state = "done"
        return self._send(self.last, 0., "Rim regrasp: observe unsupported settling")

    def _step_rim(self, hand, grip, fresh):
        updating_arc = (self.state == "rim_view" or
                        (self.state == "rim_approach" and self.path_index >= len(self.path)))
        original = self.rim
        prior = self.rim_initial
        if updating_arc and original is not None and prior is not None:
            center_stable = np.linalg.norm(original["center"] - prior["center"]) <= .006
            axis_stable = original["axis"] @ prior["axis"] >= .985
            switched = np.linalg.norm(original["rim_point"] - prior["rim_point"]) > .022
            if center_stable and axis_stable and switched:
                # The winning arc can jump as the hand occludes one camera.
                # Preserve the selected physical point on the stable opening.
                arc = prior["radial"] - (prior["radial"] @ original["axis"]) * original["axis"]
                arc /= np.linalg.norm(arc)
                radius = np.linalg.norm(prior["rim_point"] - prior["center"])
                self.rim = {**original, "radial": arc, "rim_point": original["center"] + radius * arc}
        try:
            return super()._step_rim(hand, grip, fresh)
        finally:
            self.rim = original

    def action(self, eef, mug, grip, fresh=True, confidence=0.0):
        hand = self._pose(eef)
        withdrawn = (self.state == "retry_check" or
                     (self.state == "withdraw" and self.path_index >= len(self.path)))
        if (withdrawn and self.attempt == 1 and self.late_slip
                and not self.finish_attempted and self.BUDGET - self.tick >= 102):
            self.finish_attempted = True
            self.rim_checks.clear()
            self.state = "trim_observe"
        if self.state.startswith("trim_") and hand is not None:
            return self._step_finish(hand, fresh)
        return super().action(eef, mug, grip, fresh=fresh, confidence=confidence)
