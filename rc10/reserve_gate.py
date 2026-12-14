"""Optional planners for review_gate. Dispatch uses the instruction and two RGB views."""
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from robolab_last import controller as table
from standard_last import controller as cabinet
import timing_drawers


ROUTES = frozenset((table.BANANAS, table.LIZARD))
views = cabinet.views
prompts = {"drawer": cabinet.prompts["drawer"]}


def _chroma(rgb):
    return cv2.cvtColor(rgb[120:], cv2.COLOR_RGB2YCrCb)[:, :, 1:].astype(np.float32) - 128


@lru_cache(maxsize=2)
def _surfaces(prompt):
    name = "fruit_table.npy" if prompt == table.BANANAS else "toy_table.npy"
    try:
        refs = np.load(Path(__file__).with_name(name), allow_pickle=False)
    except (OSError, EOFError) as error:
        raise ValueError("Missing surface calibration") from error
    if refs.dtype != np.uint8 or refs.shape != (4, 2, 16, 32, 3):
        raise ValueError("Bad surface calibration")
    return refs.astype(np.int16)


def plan(prompt, ordered):
    if prompt not in ROUTES:
        raise ValueError("Unsupported tabletop instruction")
    # Other instructions share both the target and the destination. Require
    # both work surfaces to agree with one observed stereo pair. Each cell
    # averages 20 x 20 RGB pixels. Fail closed beyond one mean intensity level.
    surfaces = np.stack([cv2.resize(im[260:580, x:x+640], (32, 16), interpolation=cv2.INTER_AREA)
                         for im, x in zip(ordered, (400, 280), strict=True)])
    errors = np.abs(_surfaces(prompt) - surfaces).mean(axis=(2, 3, 4))
    if errors.max(axis=1).min() > 1:
        raise ValueError("Unconfirmed tabletop pair")
    info, steps = table.plan(prompt, ordered)
    # The studio and the arm-base detector must agree on camera order.
    # Require strong evidence from both views of both source and goal.
    if info["swapped"] or min(min(v) for v in info["scores"].values()) < .80:
        raise ValueError("Uncertain tabletop landmarks")
    return info, steps


def route(images):
    # Keep every packaged reference in the competition for the stereo fit.
    scene, ordered = cabinet._match(images)
    if scene != "drawer":
        raise ValueError("Expected the open drawer")
    reference = cabinet._reference(scene)[0]
    moved = []
    for image, ref, (x, y, arm) in zip(ordered, reference, ((405, 131, 440), (202, 123, 185)), strict=True):
        diff = cv2.absdiff(image, ref)
        # The frozen planner projects the pull from the cabinet corners.
        # Confirm the pull itself is visible and the panel has not moved.
        handle = np.s_[y-12:y+13, x-16:x+17]
        score = cv2.matchTemplate(image[handle], ref[handle], cv2.TM_CCOEFF_NORMED)[0, 0]
        if score < .88 or diff[handle].mean() > 10 or diff[120:].mean() > 5:
            raise ValueError("Uncertain pull or panel")
        # The cabinet is mostly grey. A channel reversal can still match
        # the handle. Confirm the remaining colour on the stationary area.
        colour = _chroma(ref)
        if np.sum(_chroma(image) * colour) < .45 * np.sum(colour * colour):
            raise ValueError("Missing or inconsistent camera colour")
        # The same cabinet appears with two different arm starts. A crossed
        # pair can fit its stationary corners. Check both upper arm crops.
        change = diff[:40, arm-60:arm+60].mean()
        if 6 <= change <= 12 or change > 40:
            raise ValueError("Uncertain arm view")
        moved.append(change > 12)
    if moved[0] != moved[1]:
        raise ValueError("Inconsistent arm views")
    return scene


def plan_prompt(prompt, images, start):
    # review_gate.Planners.pick checks route() on both setup calls.
    return cabinet.plan_prompt(prompt, images, start)


def pick_steps(session, phases, tool, joint_row):
    return timing_drawers.pick_steps(session, phases, tool, joint_row)
