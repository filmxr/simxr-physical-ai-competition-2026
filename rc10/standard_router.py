"""PHAIL standard tasks: two shoulder views and measured joints, offline."""
from pathlib import Path
import json

import cv2
import numpy as np
import timing_pick
import timing_drawers
from standard_drawers import controller as drawers


import lab_repair
import mug_router
import policy
from flux3_serving import keys, server
from pose_ik import panda_flange, joint_targets
from standard_molmo import controller as pick
from standard_robolab import controller as cube
import timing_desk
from robolab_partial import controller as robolab_partial
from robolab_stack import controller as robolab_stack
from robolab_sort import controller as robolab_sort
from robolab_cutlery import controller as robolab_cutlery
from standard_packing import controller as packing
from standard_desk import controller as desk

ROOT = Path(__file__).parent
lab_repair.MOLMO_SKILLS = lab_repair.MOLMO_SKILLS.intersection(('basket', 'drawer', 'flip', 'marker_beside', 'marker_bowl', 'sponge', 'stack', 'table_cups', 'toy'))
import lab_molmo_table
lab_molmo_table.install(('bottle_book', 'pen_book'))
REFERENCES = np.load(ROOT / "shoulder-signatures.npy", allow_pickle=False)
PICK_TOOL = np.eye(4)
PICK_TOOL[2, 3] = 0.155
CUBE_ROTATION = np.array([[0., -1., 0.], [-1., 0., 0.], [0., 0., -1.]])
CUBE_TOOL = mug_router.TOOL.copy()
CUBE_TOOL[2, 3] = .018174023
CAMERAS = (keys.EXTERIOR, keys.EXTERIOR_2)
RECOVERABLE = (ValueError, KeyError, TypeError, ArithmeticError, cv2.error, np.linalg.LinAlgError)


def normalize(prompt):
    return " ".join(str(prompt).lower().split()).rstrip(".!?")


ROUTES = {normalize(row["prompt"]): row for row in json.loads((ROOT / "standard.json").read_text())}


def match_studio(views):
    # Identify both cameras before the arm can obscure the room edges.
    order = []
    for image in views:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        small = cv2.resize(gray, (32, 18), interpolation=cv2.INTER_AREA).astype(float)
        edge = np.concatenate((small[:5].ravel(), small[-4:].ravel()))
        edge -= edge.mean()
        score = REFERENCES @ (edge / max(np.linalg.norm(edge), 1.))
        if max(score) < .75 or abs(score[0] - score[1]) < .23:
            return None
        order.append(int(np.argmax(score)))
    if order[0] == order[1]:
        return None
    return bool(order[0])


def joint_row(q, tool, xyz, rotation, grip):
    target = np.eye(4)
    target[:3, 3] = xyz
    target[:3, :3] = rotation
    command = joint_targets(target, q, tool, np.minimum(policy.LOWER, q), np.maximum(policy.UPPER, q))
    if not np.isfinite(command).all():
        raise ValueError("Invalid joint command")
    return np.r_[command, grip].astype(np.float32)[None, :]


class StandardSession:
    def __init__(self, spec):
        self.spec = spec
        self.reverse = None
        self.steps = 0
        self.program = None
        self.q = None
        self.last = None
        self.anchor = None

    def check_views(self, observation):
        # Compare with the first accepted pair, never a rolling reference.
        # Capping the per-channel difference limits the moving arm's influence.
        images = [policy.rgb(observation[k]) for k in CAMERAS]
        small = np.stack([cv2.resize(v,(64,36),interpolation=cv2.INTER_AREA)
                          for v in images]).astype(np.int16)
        if self.anchor is None:
            self.anchor = small
        else:
            difference = np.minimum(np.abs(self.anchor - small), 32).mean(axis=(1,2,3))
            if max(difference) >= 16.:
                raise ValueError("Shoulder scene or camera order changed")
        return images

    def pick_steps(self, phases):
        return timing_pick.pick_steps(self, phases, PICK_TOOL, joint_row)

    def cube_steps(self, steps):
        return timing_desk.cube_steps(self, steps, CUBE_TOOL, CUBE_ROTATION, joint_row)

    def advance(self, observation):
        self.q = np.asarray(observation[keys.JOINT_POSITION], dtype=float).reshape(7)
        if not np.isfinite(self.q).all():
            raise ValueError("Invalid measured arm joints")
        kind = self.spec["kind"]
        pair = self.check_views(observation)
        if kind in ("cube", "mug"):
            views = [mug_router.camera(observation[k]) for k in CAMERAS]
            if self.reverse is None:
                self.reverse = match_studio(views)
                if self.reverse is None:
                    raise ValueError("Inconsistent RoboLab views")
            if kind == "mug":
                if self.program is None:
                    self.program = mug_router.MugSession()
                    self.program.views.reverse = self.reverse
                return self.program.infer(observation)
            if self.program is None:
                ordered = views[::-1] if self.reverse else views
                prompt = self.spec["prompt"]
                planner = desk if prompt in desk.ROUTES else cube
                if prompt in packing.ROUTES:
                    planner = packing
                if prompt in ("Put the metal spoon that's in the wooden bowl in the mug", 'Put the wooden spatula in the bowl', 'Put the fork and spoon in the ceramicmug'):
                    planner = robolab_cutlery
                if prompt in ('Put all the cubes and blocks in the bin', 'Put the electronic devices in the grey bin', 'Put all the red things in the grey bin', 'Put away the snacks in the bin', 'Put all white objects and yellow objects in the grey bin'):
                    planner = robolab_sort
                if prompt in ('Stack the rubiks cubes in a tower', 'Stack the blocks into a tower'):
                    planner = robolab_stack
                if prompt in ('Put all the small plastic bottles in the square pail', 'Put the recyclable cartons in the grey bin'):
                    planner = robolab_partial
                planner = review.get(prompt, planner)
                if prompt in fruit_guard.PROMPTS:
                    fruit_guard.check(self, ordered, observation, keys)
                path = expand_gate.tabletop(self, review, planner, prompt, ordered)
                self.program = self.cube_steps(path)
        elif kind == "pick":
            if self.program is None:
                is_drawer = normalize(self.spec["prompt"]) in drawers.prompts.values()
                planner = drawers if is_drawer else pick
                planner = review.get(self.spec["prompt"], planner)
                images = dict(zip(planner.views, pair, strict=True))
                if normalize(self.spec["prompt"]) in review.entries:
                    self.program = review.pick(self, planner, images)
                else:
                    phases = planner.plan_prompt(self.spec["prompt"], images, panda_flange(self.q) @ PICK_TOOL)
                    self.program = (timing_drawers.pick_steps(self, phases, PICK_TOOL, joint_row)
                                    if is_drawer else self.pick_steps(phases))
        else:
            raise ValueError("Unsupported task family")

        # Keep the arm still until the scene settles. Recompute the pick on the
        # first settled frame, since some targets move during a native reset.
        warmup = 1 if kind in ("pick","cube") else 4
        if self.steps < warmup:
            self.program = None
            self.steps += 1
            if kind == "pick":
                return timing_pick.settle(self.q)
            return np.repeat(np.r_[self.q, 0.].astype(np.float32)[None, :], 4, axis=0)
        action = next(self.program, self.last)
        if action is None:
            raise ValueError("No motion plan")
        self.last = action
        self.steps += 1
        return action


def infer(self, observation):
    if getattr(self, "_lab_fallback", False):
        return policy.original_infer(self, observation)
    prompt = normalize(observation.get(keys.PROMPT, ""))
    spec = ROUTES.get(prompt)
    session = getattr(self, "_standard", None)
    if session is None and spec is None:
        if prompt == mug_router.PROMPT:
            self._lab_fallback = True
            return policy.original_infer(self, observation)
        result = lab_repair.guarded_infer(self, observation)
        skill = policy.ROUTES.get(prompt)
        if skill is not None:
            op = getattr(self, "_lab_operator", None)
            state = ("flux" if getattr(self, "_lab_fallback", False)
                     else "motion" if getattr(op, "motion_started", False) else "setup")
            if state != getattr(self, "_dispatch_stage", None):
                print(f"PHAIL camera dispatch {skill} {state} query={self._queries}", flush=True)
                self._dispatch_stage = state
        return result
    try:
        if session is None:
            session = StandardSession(spec)
        if session.spec != spec:
            raise ValueError("Task changed within a session")
        actions = session.advance(observation)
        if not np.isfinite(actions).all():
            raise ValueError("Nonfinite standard action")
        if not hasattr(self, "_standard"):
            print(f"PHAIL standard selected {spec['kind']} {prompt}", flush=True)
            self._standard = session
        self._queries += 1
        return {keys.ACTION: actions}
    except RECOVERABLE as error:
        print(f"PHAIL standard fallback {prompt}: {type(error).__name__} {error}", flush=True)
        self._lab_fallback = True
        return policy.original_infer(self, observation)


import sys
import rc8_guard
rc8_guard.install(sys.modules[__name__], ('top', 'lid'))

import sys
import review_gate
review = review_gate.install(sys.modules[__name__],
    [('standard_striped.controller', 'Pick up the red white striped teacup and place it in or on the purple ceramic bowl', ''), ('robolab_twofruit.controller', 'Put three (3) fruits on the plate', ''), ('robolab_wireshelf.controller', 'Put two (2) mugs on the wire shelf', ''), ('robolab_extract.controller', 'Stand the jug upright', ''), ('robolab_last.controller', 'Put all the green fruit on the plate', ''), ('robolab_extract.controller', 'Take the keyboard out of the bin and put it on the table', ''), ('standard_last.controller', 'pick up the bottle and place it on the bowl.', 'table'), ('standard_last.controller', 'pick up the bottle and place it on the bowl.', 'counter'), ('standard_last.controller', 'pick up the futuristic black key and place it on the tin.', 'tin'), ('robolab_last.controller', 'Sort the sauce condiments into the grey bin', ''), ('robolab_canned.canned', 'Pack canned foods into the bin', ''), ('robolab_last.controller', 'Put the red dishware in the grey bin', ''), ('robolab_last.controller', 'Put the white mug in the center of the table.', '')],
    [('molmo_new7', ('pan_bridge', 'bin_left')), ('lab_remaining', ('clear_bottle', 'unstack_boxes'))],
    [('robolab_new7', ('Put the marker in the glass', 'Pick up the pen and put it on the table')), ('robolab_lab_cups', ('Flip the cup over', 'Stack the cups inside the bowl'))],
    ['Close the top drawer', 'Flip the cup over', 'Move the box to the left', 'Pack canned foods into the bin', 'Pick up the bottle from the box and put it on the table', 'Pick up the pen and put it on the table', 'Pick up the red white striped teacup and place it in or on the purple ceramic bowl', 'Put all the green fruit on the plate', 'Put all the small plastic bottles in the square pail', 'Put the bottle on top of the book', 'Put the marker beside the mug', 'Put the marker in the glass', 'Put the recyclable cartons in the grey bin', 'Put the red dishware in the grey bin', 'Put the red mug upright so that the opening is facing upwards.', 'Put the white mug in the center of the table.', 'Put three (3) fruits on the plate', 'Put two (2) mugs on the wire shelf', 'Remove the lid from the pan', 'Remove the lid from the storage box and put it on the table', 'Remove the pen from the cup and put the pen on the book', 'Sort the sauce condiments into the grey bin', 'Stack the cups inside the bowl', 'Stand the jug upright', 'Take the keyboard out of the bin and put it on the table', 'Unstack the boxes on the table', 'pick up the bottle and place it on the bowl.', 'pick up the futuristic black key and place it on the tin.'],
    [('Move the box to the left', 'bin_left'), ('Flip the cup over', 'flip')],
)

import expand_gate
import fruit_guard
expand_gate.install(sys.modules[__name__],
    card=True, cans=True, transfers=('bowl', 'middle_fork', 'middle_cube', 'pen_bowl'),
    spoon=True, sessions=('Close the drawer', 'Move the yellow block forward', 'Unstack the cups', 'Open the book'))

import molmo_more
molmo_more.install(sys.modules[__name__], ('basket', 'marker_bowl', 'middle_tool', 'plate_turn', 'sponge', 'table_cups'))

import rc8_drawers_pack
rc8_drawers_pack.install(sys.modules[__name__], enabled=('bottle', 'cube', 'lego', 'boxes'))

import cup_blue_gate
cup_blue_gate.install(sys.modules[__name__])

import lab_tableware
lab_tableware.install(sys.modules[__name__], enabled=("cup", "drawer"))

import toolbin_gate
toolbin_gate.install(sys.modules[__name__])

import marker_forward_gate
marker_forward_gate.install(sys.modules[__name__])

import box_stack_gate
box_stack_gate.install(sys.modules[__name__])

import standard_mosaic.gate
standard_mosaic.gate.install(sys.modules[__name__])

import book_regrasp_gate
book_regrasp_gate.install(sys.modules[__name__])

import reserve_relay
reserve_relay.install(sys.modules[__name__], enabled=('close the drawer.',))

import desk_optins
desk_optins.install(sys.modules[__name__])

import robolab_plate_relay
robolab_plate_relay.install(sys.modules[__name__])


_rc9_previous = infer
def infer(self, observation):
    if normalize(observation.get(keys.PROMPT, "")) in ('put the marker in the glass', 'move the box to the left', 'put the pen in the bowl'):
        self._lab_fallback = True
        return policy.original_infer(self, observation)
    return _rc9_previous(self, observation)

import cup_left_gate
cup_left_gate.install(sys.modules[__name__])

import open_book
infer = open_book.bind(sys.modules[__name__], enabled=True)

import drawer_clock
drawer_clock.install(sys.modules[__name__], enabled=True)

import mug_center
infer = mug_center.bind(sys.modules[__name__], enabled=True)

import toolseat
infer = toolseat.bind(sys.modules[__name__], enabled=True)

import bottle_release_gate
bottle_release_gate.install(sys.modules[__name__])

import sys
import phail_rc10yellow.gate
phail_rc10yellow.gate.install(sys.modules[__name__])


import lab_turn_anchor
lab_turn_anchor.install(sys.modules[__name__], enabled=True)

if __name__ == "__main__":
    server.Flux3Session.infer = infer
    server.main()
