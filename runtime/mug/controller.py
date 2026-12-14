import numpy as np
from scipy.spatial.transform import Rotation, Slerp


class Controller:
    HZ = 15
    BUDGET = 450
    ANCHOR = 98
    PINCH = 128
    SLOW_LIFT_END = 146
    UPRIGHT = 0.97

    def __init__(self, reference):
        if hasattr(reference, "items"):
            self.ref = {int(k): v for k, v in reference.items()}
        else:
            self.ref = dict(enumerate(reference))

        self.anchor_mug = self._pose(self.ref[self.ANCHOR]["mug"])
        self.anchor_eef = self._pose(self.ref[self.ANCHOR]["eef"])
        self.anchor_rot = self._rotation(self.anchor_mug)

        self.commands = []
        pinched = False
        for i in sorted(self.ref):
            if i <= self.ANCHOR:
                continue
            command = self.ref[i].get("command")
            if command is None:
                continue
            pose = self._pose(command[0])
            if pose is None:
                continue
            g = float(np.clip(command[1], 0.0, 1.0))
            label = str(command[3]) if len(command) > 3 else "Replay"
            if pinched and g < 0.5:
                break
            if g >= 0.5:
                pinched = True
            self.commands.append((i, pose, g, label))

        self.tick = 0
        self.attempt = 0
        self.state = "start"
        self.last = None
        self.last_grip = 0.0
        self.samples = []
        self.observations = []
        self.path = []
        self.path_index = 0
        self.schedule = []
        self.index = 0
        self.counter = 0
        self.retry_pending = False
        self.transform_rot = Rotation.identity()
        self.transform_origin = self.anchor_mug[:3].copy()
        self.start_mug = None
        self.hold_pose = None
        self.missing = 0
        self.grip_window = []
        self.saw_hold = False
        self.grasp_offsets = []
        self.loss_evidence = False
        self.late_slip = False
        self.confidence = np.inf
        self.recovery_samples = []
        self.recovery_retry = False
        self.recovery_seed = None
        self.finish_observations = []
        self.recovery_anchors = []
        for i, row in self.ref.items():
            if i < self.PINCH or not row.get("contact"):
                continue
            mug_pose = self._pose(row.get("mug"))
            tool_pose = self._pose(row.get("eef"))
            if mug_pose is None or tool_pose is None or self._vertical(mug_pose) < .57:
                continue
            relative = self._rotation(mug_pose).inv()
            self.recovery_anchors.append((
                self._vertical(mug_pose),
                relative.apply(tool_pose[:3] - mug_pose[:3]),
                relative * self._rotation(tool_pose),
            ))

    @staticmethod
    def _pose(value):
        if value is None:
            return None
        try:
            p = np.asarray(value, dtype=float).reshape(-1)
            if p.size < 7 or not np.all(np.isfinite(p[:7])):
                return None
            p = p[:7].copy()
            n = np.linalg.norm(p[3:])
            if n < 1e-6:
                return None
            p[3:] /= n
            return p
        except (TypeError, ValueError, OverflowError):
            return None

    @staticmethod
    def _rotation(p):
        return Rotation.from_quat(p[[4, 5, 6, 3]])

    @staticmethod
    def _pack(xyz, rotation):
        q = rotation.as_quat()
        return np.concatenate((np.asarray(xyz, dtype=float), q[[3, 0, 1, 2]]))

    @staticmethod
    def _vertical(p):
        return 1.0 - 2.0 * (p[4] ** 2 + p[5] ** 2)

    @staticmethod
    def _wrap(a):
        return np.arctan2(np.sin(a), np.cos(a))

    def _yaw(self, mug):
        r = (self._rotation(mug) * self.anchor_rot.inv()).as_matrix()
        return np.arctan2(r[1, 0] - r[0, 1], r[0, 0] + r[1, 1])

    def _valid_mug(self, value):
        p = self._pose(value)
        if p is None:
            return None
        if not (0.10 < p[0] < 0.85 and abs(p[1]) < 0.55):
            return None
        if not (0.015 < p[2] < 0.55):
            return None
        return p

    def _send(self, pose, grip, label):
        p = pose.copy()
        p[3:] /= max(np.linalg.norm(p[3:]), 1e-12)
        if self.last is not None and np.dot(p[3:], self.last[3:]) < 0:
            p[3:] *= -1
        self.last = p.copy()
        self.last_grip = float(np.clip(grip, 0.0, 1.0))
        return p, self.last_grip, label

    def _transform(self, pose):
        xyz = self.transform_origin + self.transform_rot.apply(
            pose[:3] - self.anchor_mug[:3]
        )
        return self._pack(xyz, self.transform_rot * self._rotation(pose))

    def _estimate_transform(self):
        usable = [
            p for p in self.samples
            if self._vertical(p) < -0.60
            and abs(p[2] - self.anchor_mug[2]) < 0.035
        ]
        if not usable:
            return False

        positions = np.array([p[:3] for p in usable])
        center = np.median(positions, axis=0)
        good = np.linalg.norm(positions[:, :2] - center[:2], axis=1) < 0.025
        if not np.any(good):
            return False

        usable = [p for p, keep in zip(usable, good) if keep]
        center = np.median([p[:3] for p in usable], axis=0)
        angles = np.array([self._yaw(p) for p in usable])
        differences = self._wrap(angles[:, None] - angles[None, :])
        pivot = angles[np.argmin(np.sum(np.abs(differences), axis=1))]
        yaw = self._wrap(pivot + np.median(self._wrap(angles - pivot)))

        if self.attempt == 0:
            yaw = float(np.clip(yaw, -0.55, 0.55))

        center[2] = self.anchor_mug[2] + np.clip(
            center[2] - self.anchor_mug[2], -0.004, 0.004
        )
        self.transform_origin = center.copy()
        self.transform_rot = Rotation.from_rotvec([0.0, 0.0, yaw])
        self.start_mug = center.copy()
        return True

    def _segment(self, start, end, speed=0.012, angular_speed=0.095,
                 minimum=3):
        a = self._rotation(start)
        b = self._rotation(end)
        distance = np.linalg.norm(end[:3] - start[:3])
        angle = (b * a.inv()).magnitude()
        n = max(
            minimum,
            int(np.ceil(1.35 * distance / speed)),
            int(np.ceil(1.35 * angle / angular_speed)),
        )
        t = np.arange(1, n + 1, dtype=float) / n
        u = t * t * (3.0 - 2.0 * t)
        rotations = Slerp(
            [0.0, 1.0],
            Rotation.from_quat(np.stack((a.as_quat(), b.as_quat()))),
        )(u)
        return [
            self._pack(start[:3] + s * (end[:3] - start[:3]), r)
            for s, r in zip(u, rotations)
        ]

    def _set_path(self, path, state):
        self.path = path
        self.path_index = 0
        self.state = state

    def _next_path(self):
        if self.path_index >= len(self.path):
            return None
        p = self.path[self.path_index]
        self.path_index += 1
        return p

    def _begin_clearance(self, eef):
        self.samples = []
        self.observations = []
        self.counter = 0
        target = eef.copy()
        target[2] = max(eef[2], self.anchor_eef[2] + 0.012)
        path = self._segment(eef, target, speed=0.014, minimum=4)
        self._set_path(path, "clearance")

    def _begin_approach(self, eef):
        target = self._transform(self.anchor_eef)
        above = target.copy()
        above[2] = max(target[2] + 0.012, min(eef[2], target[2] + 0.075))
        path = self._segment(eef, above, speed=0.015, angular_speed=0.11)
        path += self._segment(above, target, speed=0.011, minimum=4)
        path += [target.copy() for _ in range(3)]
        self._set_path(path, "approach")

    @staticmethod
    def _resample(items, n):
        if n >= len(items):
            return list(items)
        if n <= 0:
            return []
        idx = np.rint(np.linspace(0, len(items) - 1, n)).astype(int)
        return [items[j] for j in idx]

    def _begin_replay(self):
        early = []
        late = []
        for i, pose, g, label in self.commands:
            item = (i, self._transform(pose), g, label)
            if i <= self.SLOW_LIFT_END:
                early.append(item)
                if i == self.PINCH:
                    early.extend([item] * 6)
                elif self.PINCH < i <= self.SLOW_LIFT_END:
                    early.append(item)
            else:
                late.append(item)

        available = max(1, self.BUDGET - self.tick - 34)
        if len(early) + len(late) <= available:
            self.schedule = early + late
        elif available >= len(early) + 1:
            self.schedule = early + self._resample(late, available - len(early))
        else:
            self.schedule = self._resample(early + late, available)

        self.index = 0
        self.observations = []
        self.counter = 0
        self.state = "replay"

    def _missed_grasp(self, frame, eef):
        if self.attempt != 0 or frame < 177 or frame > 225:
            return False
        if self.BUDGET - self.tick < 245:
            return False
        if self.start_mug is None or eef[2] < self.start_mug[2] + 0.19:
            return False

        recent = [
            p for t, p in self.observations
            if self.tick - t < 18
        ]
        if len(recent) < 13:
            return False

        xyz = np.asarray([p[:3] for p in recent])
        vertical = np.asarray([self._vertical(p) for p in recent])
        displacement = np.linalg.norm(
            xyz[:, :2] - self.start_mug[:2], axis=1
        )
        inverted = (
            (vertical < -0.95)
            & (np.abs(xyz[:, 2] - self.start_mug[2]) < 0.009)
            & (displacement < 0.021)
        )
        if np.mean(inverted) < 0.92:
            return False
        if not np.all(inverted[-5:]):
            return False

        spread = np.max(np.ptp(xyz, axis=0))
        if spread > 0.018:
            return False
        if spread < 1e-9 and frame < 200:
            return False
        return True

    def _begin_settle(self, pose, retry=False):
        self.hold_pose = pose.copy()
        self.retry_pending = retry
        self.counter = 0
        self.state = "settle"

    def _begin_withdraw(self, eef):
        start = eef.copy()
        if self.retry_pending:
            target = start.copy()
            target[2] = max(start[2] + 0.025, self.anchor_eef[2] + 0.018)
            path = self._segment(start, target, speed=0.012, minimum=5)
        else:
            direction = -self._rotation(start).apply([0.0, 0.0, 1.0])
            direction[2] = max(0.55, direction[2])
            if self.observations:
                center = np.median(
                    [p[:3] for _, p in self.observations[-8:]], axis=0
                )
                outward = start[:2] - center[:2]
                if np.dot(direction[:2], outward) < 0.0:
                    direction[:2] *= 0.0
            direction /= np.linalg.norm(direction)
            clear = start.copy()
            clear[:3] += 0.048 * direction
            high = clear.copy()
            high[2] = max(clear[2] + 0.055, 0.31)
            path = self._segment(start, clear, speed=0.009, minimum=6)
            path += self._segment(clear, high, speed=0.013, minimum=5)

        remaining = max(1, self.BUDGET - self.tick - 1)
        self._set_path(self._resample(path, remaining), "withdraw")

    def _record_grasp(self, measured, mug, hand):
        if self.state != "replay" or self.last_grip < .9:
            return
        if not np.isfinite(measured):
            return
        self.grip_window.append(measured)
        self.grip_window = self.grip_window[-5:]
        if mug is None:
            self.loss_evidence = False
            return
        offset = self._rotation(hand).inv().apply(mug[:3] - hand[:3])
        if .72 < measured < .94:
            self.saw_hold = True
            self.grasp_offsets.append(offset)
            self.grasp_offsets = self.grasp_offsets[-6:]
        displacement = (np.linalg.norm(offset - np.median(self.grasp_offsets, axis=0))
                        if self.grasp_offsets else 0.)
        # Clear an earlier transient as soon as current readings look held again.
        self.loss_evidence = bool(
            self.saw_hold and len(self.grip_window) >= 3
            and min(self.grip_window[-3:]) >= .975
            and .56 < self._vertical(mug) < self.UPRIGHT
            and displacement > .022
        )

    def _partial_retry(self, hand, sample):
        if self.BUDGET - self.tick < 115:
            return False
        if sample is None or self.confidence > 5.8:
            return False
        if not (.27 < sample[0] < .67 and abs(sample[1]) < .29
                and abs(sample[2] - self.anchor_mug[2]) < .040):
            return False
        # Calibration from the first confirmed vertical pinch in trace02.
        # The loaded-roll wrist transform cannot approach this handle from above.
        mug_rot = self._rotation(sample)
        handle_point = sample[:3] + mug_rot.apply([.054, -.003, .018])
        direction = mug_rot.apply([0., -1., 0.])
        direction[2] = 0.
        length = np.linalg.norm(direction)
        if length < .35:
            return False
        closure = direction / length
        down = np.array([0., 0., -1.])
        axes = np.column_stack((closure, np.cross(down, closure), down))
        current_axes = self._rotation(hand).as_matrix()
        choices = (axes, axes @ np.diag([-1., -1., 1.]))
        aligned = max(choices, key=lambda a: np.trace(current_axes.T @ a))
        grasp = self._pack(handle_point + [0., 0., .150], Rotation.from_matrix(aligned))
        if not (.20 < grasp[0] < .75 and abs(grasp[1]) < .38 and .16 < grasp[2] < .36):
            return False
        raised = hand.copy()
        raised[2] = max(hand[2], grasp[2] + .052)
        pregrasp = grasp.copy()
        pregrasp[2] += .050
        path = self._segment(hand, raised, speed=.017) + self._segment(raised, pregrasp, speed=.017)
        path += self._segment(pregrasp, grasp, speed=.008)
        if len(path) + 77 >= self.BUDGET - self.tick:
            return False
        self.attempt += 1
        self.recovery_seed = sample.copy()
        self.recovery_retry = True
        self._set_path(path, "partial_approach")
        return True

    def _begin_partial_roll(self, hand, mug):
        orientation = self._rotation(mug)
        axis = orientation.apply([0., 0., 1.])
        correction = np.cross(axis, [0., 0., 1.])
        angle = float(np.arccos(np.clip(axis[2], -1, 1)))
        if np.linalg.norm(correction) < 1e-5 or angle > np.deg2rad(40):
            return False
        wrist = self._rotation(hand)
        pivot = mug[:3].copy()
        path = []
        if angle > .05:
            unit = correction / np.linalg.norm(correction)
            for theta in np.linspace(0, angle, max(4, int(np.ceil(angle / .024))) + 1)[1:]:
                turn = Rotation.from_rotvec(unit * theta)
                candidate = pivot + turn.apply(hand[:3] - pivot)
                candidate[2] += .006 * theta / angle
                if not (.20 < candidate[0] < .75 and abs(candidate[1]) < .38 and .16 < candidate[2] < .39):
                    return False
                path.append(self._pack(candidate, turn * wrist))
        path.extend([path[-1].copy() if path else hand.copy()] * 6)
        self._set_path(path, "partial_roll")
        self.finish_observations = []
        return True

    def action(self, eef, mug, grip, fresh=True, confidence=0.0):
        self.tick += 1
        hand = self._pose(eef)
        obj = self._valid_mug(mug)

        if hand is None:
            if self.last is None:
                fallback = self._pose(self.ref[0]["eef"])
                if fallback is None:
                    fallback = self.anchor_eef.copy()
                return self._send(fallback, 0.0, "Wait for hand pose")
            return self._send(self.last, self.last_grip, "Hold hand target")

        if self.last is None:
            self.last = hand.copy()
            try:
                self.last_grip = float(
                    np.clip(np.asarray(grip).reshape(-1)[0], 0.0, 1.0)
                )
                if not np.isfinite(self.last_grip):
                    self.last_grip = 0.0
            except (TypeError, ValueError, IndexError):
                self.last_grip = 0.0

        # Keep the original three-command observation history for approach and
        # replay. Count distinct RGB frames only for the new recovery checks.
        if obj is None:
            self.missing += 1
        else:
            self.missing = 0
            self.observations.append((self.tick, obj.copy()))
            self.observations = self.observations[-35:]
            if self.state in ("start", "clearance", "observe", "retry_check"):
                self.samples.append(obj.copy())
                self.samples = self.samples[-12:]
        if fresh:
            self.confidence = confidence
            measured_grip = float(grip)
            self._record_grasp(measured_grip, obj, hand)
            if obj is not None and self.state in ("partial_check", "partial_finish"):
                self.finish_observations.append((measured_grip, obj.copy()))
                self.finish_observations = self.finish_observations[-7:]
            if self.state == "retry_check":
                self.recovery_samples.append(obj.copy() if obj is not None else None)
                self.recovery_samples = self.recovery_samples[-7:]

        if self.tick > self.BUDGET:
            return self._send(self.last, self.last_grip, "Hold final target")

        while True:
            if self.state == "start":
                self._begin_clearance(hand)
                if obj is not None:
                    self.samples.append(obj.copy())
                return self._send(hand, 0.0, "Open gripper")

            if self.state == "clearance":
                p = self._next_path()
                if p is not None:
                    return self._send(p, 0.0, "Retract above mug")
                self.state = "observe"
                self.counter = 0
                continue

            if self.state == "observe":
                self.counter += 1
                upright = [
                    self._vertical(p) > 0.90 for p in self.samples[-6:]
                ]
                if len(upright) >= 5 and all(upright):
                    self.state = "done"
                    continue
                if (
                    self.counter >= 3
                    and self.missing <= 2
                    and len(self.samples) >= 3
                    and self._estimate_transform()
                ):
                    self._begin_approach(hand)
                    continue
                return self._send(self.last, 0.0, "Observe mug pose")

            if self.state == "approach":
                p = self._next_path()
                if p is not None:
                    return self._send(p, 0.0, "Approach above handle")
                self._begin_replay()
                continue

            if self.state == "replay":
                if self.index >= len(self.schedule):
                    self._begin_settle(self.last)
                    continue

                frame, pose, g, label = self.schedule[self.index]

                if self._missed_grasp(frame, hand):
                    self._begin_settle(self.last, retry=True)
                    continue
                if self.loss_evidence and frame >= 240 and self.attempt == 0:
                    self.late_slip = True
                    if self.BUDGET - self.tick >= 145 and self.confidence <= 5.8:
                        self._begin_settle(hand, retry=True)
                        return self._send(hand, self.last_grip, "Recover after confirmed late slip")

                self.index += 1
                return self._send(pose, g, label)

            if self.state == "settle":
                self.counter += 1
                duration = 3 if self.retry_pending else 10
                if self.counter <= duration:
                    return self._send(
                        self.hold_pose, self.last_grip, "Allow contact to settle"
                    )
                self.state = "release"
                self.counter = 0
                continue

            if self.state == "release":
                self.counter += 1
                duration = 5 if self.retry_pending else 8
                if self.counter <= duration:
                    return self._send(self.hold_pose, 0.0, "Release handle")
                self._begin_withdraw(hand)
                continue

            if self.state == "withdraw":
                p = self._next_path()
                if p is not None:
                    return self._send(p, 0.0, "Clear hand from mug")
                self.samples = []
                self.recovery_samples = []
                self.counter = 0
                self.state = "retry_check"
                continue

            if self.state == "retry_check":
                self.counter += 1
                remaining = self.BUDGET - self.tick
                recent = self.samples[-7:]
                if self.attempt >= 1:
                    self.state = "done"
                    continue
                if len(recent) >= 5 and self.missing == 0:
                    vertical = np.array([self._vertical(p) for p in recent])
                    if np.all(vertical > self.UPRIGHT):
                        self.state = "done"
                        continue
                    positions = np.array([p[:3] for p in recent])
                    settled = np.linalg.norm(np.ptp(positions, axis=0)) < .018
                    distinct = [p for p in self.recovery_samples if p is not None]
                    if (settled and self.late_slip and len(distinct) >= 5
                            and all(.66 < self._vertical(p) < self.UPRIGHT for p in distinct)):
                        if self._partial_retry(hand, distinct[-1]):
                            continue
                        if self.counter >= 25:
                            self.state = "done"
                            return self._send(hand, 0.0, "Retry unavailable: pose confidence or budget")
                    minimum = 215 if self.retry_pending else 235
                    if remaining >= minimum and np.all(vertical < -.90) and np.all(
                        np.abs(positions[:, 2] - self.anchor_mug[2]) < .018
                    ):
                        self.attempt += 1
                        self.retry_pending = False
                        self.observations = []
                        self.counter = 0
                        self.state = "observe"
                        continue
                if self.counter >= 25:
                    self.state = "done"
                    continue
                return self._send(self.last, 0.0, "Verify settled mug before ending")

            if self.state == "partial_approach":
                target = self._next_path()
                if target is not None:
                    return self._send(target, 0.0, "Retry approach to partly upright handle")
                self.hold_pose = self.last.copy()
                self.counter = 0
                self.state = "partial_check"
                self.finish_observations = []
                continue

            if self.state == "partial_check":
                self.counter += 1
                if self.counter <= 12:
                    return self._send(self.hold_pose, 1.0, "Verify retry grasp")
                recent = self.finish_observations[-3:]
                if len(recent) >= 3 and all(.65 < g < .966 for g, _ in recent) and self.confidence <= 5.8:
                    latest = recent[-1][1]
                    if np.linalg.norm(latest[:3] - self.recovery_seed[:3]) < .028:
                        if self._begin_partial_roll(hand, latest):
                            continue
                self._begin_withdraw(hand)
                return self._send(hand, 0.0, "Retry grasp not verified")

            if self.state == "partial_roll":
                target = self._next_path()
                if target is not None:
                    if fresh and float(grip) >= .985:
                        self._begin_withdraw(hand)
                        return self._send(hand, 0.0, "Recover stopped: retention lost again")
                    return self._send(target, 1.0, "Recover with a shorter supported roll")
                self.counter = 0
                self.finish_observations = []
                self.state = "partial_finish"
                continue

            if self.state == "partial_finish":
                self.counter += 1
                recent = self.finish_observations[-4:]
                if len(recent) >= 4 and all(self._vertical(p) > self.UPRIGHT for _, p in recent):
                    self._begin_settle(self.last)
                    continue
                if self.counter <= 15:
                    return self._send(self.last, 1.0, "Verify near-vertical pose before release")
                self._begin_withdraw(hand)
                return self._send(hand, 0.0, "Recover stopped: final angle unverified")

            return self._send(self.last, 0.0, "Hold clear")
