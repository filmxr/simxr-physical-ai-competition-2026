"""Explicit RC9 binding for the unchanged yellow stacking reserve."""
import cv2
import numpy as np

from reserve_relay import BUSY
from toolbin_gate import camera
from .opt_in import PROMPT, Reserve


_ACTIVE = BUSY + (
    "_toolbin", "_box_stack", "_rc8marker_session", "_book_session", "_cup_left",
    "_desk_instruction", "_tableware_prompt", "_robolab_plate_session",
    "_reserve_instruction", "_reserve_setup", "_plate_reserve",
)


def _bin_tint(rgb, x, y):
    # Compare the same material across cameras despite differences in lighting.
    red, green, blue = rgb[y-6:y+6, x-12:x+12].mean(axis=(0, 1))
    return (green + blue) / 2 - red


def _consistent(router, obs, swapped):
    """Veto contradictory home views before releasing either setup reply."""
    def small(key):
        rgb = camera(obs[key])
        return rgb if rgb.shape[0] == 360 else cv2.resize(rgb, (640, 360))

    left, right = router.CAMERAS[::-1] if swapped else router.CAMERAS
    tints = [_bin_tint(small(left), 385, 170), _bin_tint(small(right), 322, 187)]
    if router.keys.WRIST in obs:
        wrist = small(router.keys.WRIST)
        tints.append(_bin_tint(wrist, 219, 172))
        # Fixed blue block and adjacent orange puzzle face beside the bin.
        r, g, b = wrist[155:186, 389:413].mean(axis=(0, 1))
        red, _, blue = wrist[211:245, 346:386].mean(axis=(0, 1))
        if b - max(r, g) < 35 or red - blue < 45:
            return False
    return max(tints) - min(tints) <= 12


def install(router):
    """Opt in once after RC9's existing hooks, before binding the session."""
    key = router.normalize(PROMPT)
    if (getattr(router, "_phail_rc10yellow_installed", False)
            or any(key in registry for registry in (
                router.ROUTES, router.policy.ROUTES, router.review.entries,
                router._reserve_prompts, router._drawer_pack_prompts))):
        raise ValueError("Conflicting yellow stacking binding")
    previous, keys = router.infer, router.keys

    def defer(owner, obs):
        owner._phail_rc10yellow = None
        owner._lab_fallback = True
        return router.policy.original_infer(owner, obs)

    def infer(owner, obs):
        bound = getattr(owner, "_phail_rc10yellow", None)
        text = obs.get(keys.PROMPT)
        matches = isinstance(text, str) and text == PROMPT
        if bound is None and not matches:
            return previous(owner, obs)
        if not matches or getattr(owner, "_lab_fallback", False):
            return defer(owner, obs)
        if bound is None:
            if (getattr(owner, "_queries", 0) or getattr(owner, "_reserve_delegate", False)
                    or any(getattr(owner, flag, None) is not None for flag in _ACTIVE)):
                return defer(owner, obs)
            bound = Reserve(enabled=True), keys.WRIST in obs
        reserve, wrist = bound
        setup = reserve.program is None
        if wrist != (keys.WRIST in obs):
            return defer(owner, obs)
        reply = reserve.advance(router, obs)
        if reply is None or (setup and not _consistent(router, obs, reserve.entry["swapped"])):
            return defer(owner, obs)
        owner._phail_rc10yellow = bound
        owner._queries = getattr(owner, "_queries", 0) + 1
        return reply

    router._phail_rc10yellow_installed = True
    router.infer = infer
