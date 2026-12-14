"""Two observation-gated planners using the parent StandardSession and desk clock."""
import sys

import cv2
import numpy as np

from rc8_drawers_pack import STUDIO_HOME
from reserve_relay import BUSY
from robolab_rc8orange import controller as cup
from robolab_rc8unstack import controller as tower
from toolbin_gate import camera, packet


PLANNERS = {cup.PROMPT: cup, tower.PROMPT: tower}


def plane_rays(pixels):
    """Horizontal ray offsets per unit height, in common calibrated axes."""
    uv = (np.asarray(pixels) - [639.5, 359.5]) / [-500., 500.]
    rays = tower.AXES.apply(np.column_stack((uv, np.ones(2))))
    return rays[:, :2] / rays[:, 2:]


def tower_disagreement(ordered):
    # A crossed pair can triangulate to a plausible height. Compare the
    # apparent horizontal shifts independently in each camera, averaging
    # over all three sticker grids to reduce integer-pixel rounding noise.
    views = [tower.locate(im, i)[0] for i, im in enumerate(ordered)]
    shifts = [plane_rays(seen) - plane_rays(level[0])
              for seen, level in zip(zip(*views), tower.LEVELS, strict=True)]
    left, right = np.mean(shifts, axis=0)
    return np.linalg.norm(left - right)


def plan(prompt, ordered):
    """Called by the existing planner registry on both home observations."""
    planner = PLANNERS[prompt]
    info, steps = planner.plan(prompt, ordered)
    if info["swapped"]:
        raise ValueError("Shoulder mount disagrees with studio order")
    if planner is tower:
        # A strongly tinted bin occurs in a similar scene. Check each rim
        # separately so a neutral view cannot hide a contradictory one.
        for i, (x, y, r, b) in enumerate(tower.CROPS["rim"]):
            rim = ordered[i][y:b, x:r]
            score = cv2.matchTemplate(rim, tower.reference("rim", i), cv2.TM_CCOEFF_NORMED)
            green_cast = rim[:, :, 1].astype(np.int16) - rim[:, :, 0]
            if score.item() < .93 or abs(np.median(green_cast)) > 14:
                raise ValueError("Unconfirmed grey bin")
        if tower_disagreement(ordered) > .004:
            raise ValueError("Inconsistent stereo tower displacement")
    return info, steps


def check_wrist(prompt, value):
    rgb = cv2.resize(camera(value), (640, 360))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.int16)
    # Both bright finger fasteners should be resolved at open home.
    for patch in (gray[253:289, 186:225], gray[248:285, 553:595]):
        if patch.max() < 175 or np.max(abs(np.diff(patch, axis=1))) < 45:
            raise ValueError("Unclear open hand")
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    if prompt == cup.PROMPT:
        # Allow the spoon and cup to shift together during reset. The dark
        # masher should remain in the central wooden bowl.
        plate = hsv[52:246, :226]
        blue = cv2.inRange(plate, (82, 100, 80), (112, 255, 255))
        orange = cv2.inRange(plate, (7, 130, 120), (32, 255, 255))
        if (not 650 < np.count_nonzero(blue) < 2800 or np.count_nonzero(orange) < 2400
                or (plate[:, :, 2] > 215).mean() < .55
                or (gray[147:199, 300:342] < 110).mean() < .40):
            raise ValueError("Unconfirmed utensils at wrist")
    else:
        # Confirm the banana above the red bowl and the open grey bin.
        yellow = cv2.inRange(hsv[:120, 370:580], (21, 140, 130), (34, 255, 255))
        red, green, blue = rgb[161:215, 416:480].mean((0, 1))
        bin_color = rgb[105:240, 95:188].mean((0, 1))
        if (not 3500 < np.count_nonzero(yellow) < 8000 or red - max(green, blue) < 40
                or np.ptp(bin_color) > 25 or not 95 < bin_color.mean() < 195):
            raise ValueError("Unconfirmed bin or bowl at wrist")


def install(router):
    previous, keys = router.infer, router.keys
    entries = {router.normalize(p) for p in PLANNERS}
    if len(entries) != 2 or entries & (router.ROUTES.keys() | router.review.entries.keys()
                                       | router.policy.ROUTES.keys() | router._reserve_prompts):
        raise ValueError("Conflicting desk planner")
    for text in entries:
        router.review.entries[text] = (sys.modules[__name__], set())

    def refuse(owner, obs):
        owner._lab_fallback = True
        return router.policy.original_infer(owner, obs)

    def infer(owner, obs):
        active = getattr(owner, "_desk_instruction", None)
        raw = obs.get(keys.PROMPT)
        prompt = raw if isinstance(raw, str) else ""
        if active is None and prompt not in PLANNERS:
            return previous(owner, obs)
        if getattr(owner, "_lab_fallback", False) or (active is not None and prompt != active):
            return refuse(owner, obs)
        if active is None and (getattr(owner, "_queries", 0) or getattr(owner, "_reserve_delegate", False)
                               or any(getattr(owner, attr, None) is not None for attr in BUSY)):
            return refuse(owner, obs)
        try:
            session = (router.StandardSession(dict(kind="cube", prompt=prompt))
                       if active is None else owner._standard)
            setup = session.steps < 2
            _, q = packet(router, obs, setup)
            if setup:
                if np.max(abs(q - STUDIO_HOME)) > .05:
                    raise ValueError("Expected home posture")
                if keys.WRIST in obs:
                    check_wrist(prompt, obs[keys.WRIST])
                elif getattr(owner, "_desk_wrist", False):
                    raise ValueError("Lost wrist during setup")
            rows = session.advance(obs)
            if (rows.dtype != np.float32 or rows.ndim != 2 or rows.shape[1] != 8
                    or not 1 <= len(rows) <= router.timing_desk.MAX_ROWS or not np.isfinite(rows).all()
                    or np.any(rows[:, :7] < router.policy.LOWER - .005)
                    or np.any(rows[:, :7] > router.policy.UPPER + .005)
                    or not np.isin(rows[:, 7], (0., 1.)).all()):
                raise ValueError("Invalid desk reply")
        except router.RECOVERABLE + (IndexError, StopIteration, OSError):
            return refuse(owner, obs)
        owner._standard = session
        owner._desk_instruction = prompt
        owner._desk_wrist = keys.WRIST in obs
        owner._queries = getattr(owner, "_queries", 0) + 1
        return {keys.ACTION: rows}

    router.infer = infer
