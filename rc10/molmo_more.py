"""Additional MolmoSpaces LAB programs for the initialized camera router."""
PROMPTS = {
    "basket": "remove the cube from the basket",
    "plate_turn": "flip over the plate",
    "marker_bowl": "put the marker in the bowl",
    "middle_tool": "put the screwdriver in the drawer and close it",
    "sponge": "remove the sponge from the drawer",
    "table_cups": "stack the cups",
}


def install(router, enabled):
    selected = frozenset(enabled)
    if len(selected) != len(enabled) or not selected <= PROMPTS.keys():
        raise ValueError("Invalid LAB selection")
    routes = router.policy.ROUTES
    for name in selected:
        text = PROMPTS[name]
        if text in router.ROUTES or routes.get(text, name) != name:
            raise ValueError("Conflicting LAB instruction")
        if name not in ("plate_turn", "middle_tool") and (
                routes.get(text) != name or name not in router.lab_repair.MOLMO_SKILLS):
            raise ValueError("Missing original LAB binding")
    if "plate_turn" in selected:
        import lab_plate_route
        lab_plate_route.install()
    if "middle_tool" in selected:
        import molmo_rc8toolpair
        molmo_rc8toolpair.install(("middle_tool",))
    objects = selected & {"basket", "sponge"}
    if objects:
        import lab_objects
        lab_objects.install(objects)

    # Keep other packages' dispatch and all per-request room/order checks.
    previous = router.infer
    by_prompt = {PROMPTS[name]: name for name in selected}
    keys = router.keys

    def infer(owner, obs):
        if getattr(owner, "_lab_fallback", False):
            return previous(owner, obs)
        skill = by_prompt.get(router.normalize(obs.get(keys.PROMPT, "")))
        active = getattr(owner, "_more_skill", None)
        if active is None and skill is None:
            return previous(owner, obs)
        try:
            if active is None:
                if getattr(owner, "_queries", 0) or any(
                        getattr(owner, name, None) is not None
                        for name in ("_standard", "_native_route", "_lab_operator", "_drawer_session")):
                    raise ValueError("Late LAB selection")
            elif active != skill:
                raise ValueError("Changed LAB instruction")
            if not getattr(getattr(owner, "_lab_operator", None), "motion_started", False):
                check_start(router, skill, obs)
            owner._more_skill = skill
        except router.RECOVERABLE + (IndexError,):
            owner._lab_fallback = True
            return router.policy.original_infer(owner, obs)
        return previous(owner, obs)

    router.infer = infer


def check_start(router, skill, obs):
    """Check both views before the first hold. The original controller still fits the target."""
    import cv2
    import numpy as np

    pair = [router.policy.rgb(obs[k]) for k in router.CAMERAS]
    room = router.lab_repair.recorded_room(pair)
    if not room or room[0] != "molmo":
        raise ValueError("Unrecognized LAB shoulders")
    if room[1]:
        pair.reverse()
    wrist = router.policy.rgb(obs[router.keys.WRIST])
    if np.ptp(wrist) < 24:
        raise ValueError("Missing wrist detail")

    def components(mask):
        return cv2.connectedComponentsWithStats(mask.astype(np.uint8))[2][1:]

    for rgb in pair:
        # Calibrated tabletop common to both shoulders, excluding the arm base.
        h, s, v = cv2.split(cv2.cvtColor(rgb[150:338, 165:480], cv2.COLOR_RGB2HSV))
        color = (s > 70) & (v > 38)
        if skill == "plate_turn":
            # A matching red rim can also surround a block or fruit.
            if any(area >= 30 for *_, area in components(color & (h > 12) & (h < 164))):
                raise ValueError("Occupied plate")
        elif skill == "marker_bowl":
            # The marker beside a tall red mug has the same barrel geometry.
            red = components(color & ((h < 9) | (h > 165)))
            if sum(1.35 < w / height < 2.45 and area > 300 and area > .45 * w * height
                   for _, _, w, height, area in red) != 1:
                raise ValueError("Missing wide bowl")
        elif skill == "table_cups":
            # Small blocks can also satisfy the three-color stereo search.
            items = [b for b in components(color) if b[4] > 45]
            if len(items) != 3 or not all(15 <= w <= 75 and 17 <= height <= 80 and area > 220
                                          and .55 < w / height < 1.55 for _, _, w, height, area in items):
                raise ValueError("Three upright cups required")
        elif skill in ("basket", "sponge"):
            # Reject other tabletop items in either shoulder. The target is inside.
            if any(area >= 16 for *_, area in components(color)):
                raise ValueError("Unexpected tabletop item")
            if skill == "basket":
                from lab_basket_geometry import observed_hull
                # Require the rim below the cabinet band and the base in
                # reach under the wrist, excluding the distant basket.
                hull = observed_hull(rgb)
                if hull is None or hull[:, 1].min() < 130 or hull[:, 1].max() < 258:
                    raise ValueError("Missing basket silhouette")

    if skill == "basket" and np.mean(wrist[:130, 200:430] < 60) < .7:
        raise ValueError("Wrist outside basket")
    if skill == "sponge":
        # The handle detector only needs one view. Independently require the
        # side panel and a protruding middle drawer in the opposite camera.
        from lab_drawer_geometry import drawer_front
        from lab_start_geometry import camera_pair
        cal = camera_pair(router.policy.CALIBRATION[skill]["shoulders"])
        side = cv2.cvtColor(pair[1], cv2.COLOR_RGB2GRAY)
        if (np.mean(side[130:270, 350:490] < 55) < .85
                or np.mean(side[180:200, 270:292] < 55) < .7
                or np.mean(side[118:138, 270:292] < 55) > .5
                or drawer_front(pair, cal, False, middle=True) is None):
            raise ValueError("Inconsistent open drawer")
        h, s, v = cv2.split(cv2.cvtColor(wrist, cv2.COLOR_RGB2HSV))
        if not any(area > 1000 for *_, area in components((h >= 16) & (h <= 48) & (s >= 46) & (v >= 33))):
            raise ValueError("Missing wrist sponge")
