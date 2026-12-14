"""Last, optional layer for the frozen router. Instructions and observations only."""
import cv2
import numpy as np

from rc8_drawers_pack import LAB_HOME, STUDIO_HOME, _packet, _rgb

DRAWER = "close the drawer."
PLATE = "Flip over the plate"
SUPPORTED = {DRAWER, PLATE, "Move the bananas to the bagel plate", "Put the lizard away in the bin"}
BUSY = ("_standard", "_native_route", "_lab_operator", "_drawer_session", "_review_instruction",
        "_expanded_prompt", "_drawer_pack_session", "_cup_blue", "_rc8pairs_session", "_more_skill")


def tile_color(rgb, min_fraction):
    """Mean RGB of the dark blue floor in the exposed part of a view."""
    red, green, blue = cv2.split(rgb.astype(np.int16))
    tile = (blue < 80) & (blue - red >= 11) & (blue - green >= 7)
    if tile.mean() < min_fraction:
        raise ValueError("Missing blue floor")
    return rgb[tile].mean(axis=0)


def drawer_wrist(pair, obs, keys, lab):
    """Check a supplied third view at open-gripper home, before either setup reply."""
    if keys.WRIST not in obs:
        return  # The archived native planner also runs with just two shoulders.
    wrist = _rgb(obs[keys.WRIST])
    if any(np.array_equal(wrist, side) for side in pair):
        raise ValueError("Duplicated shoulder at wrist")
    wrist = cv2.resize(wrist, (640, 360))
    gray = cv2.cvtColor(wrist, cv2.COLOR_RGB2GRAY)
    # The light pull is isolated against a dark front. Its projection is
    # vertical in the laboratory and broad and oblique above the tiled floor.
    mask = cv2.inRange(gray, 95, 205)
    _, labels, parts, _ = cv2.connectedComponentsWithStats(mask)
    if lab:
        pulls = [(i, y, h) for i, (x, y, w, h, area) in enumerate(parts[1:], 1)
                 if 220 <= x <= 305 and 35 <= y <= 105 and 30 <= w <= 75
                 and 110 <= h <= 180 and 1600 <= area <= 4400]
        # Other middle-drawer tasks have the same handle but a payload on
        # the tabletop visible beyond the right edge of the cabinet.
        table = wrist[:145, 550:]
        blocked = (table.min(axis=2) < 155) | (np.ptp(table, axis=2) > 28)
        if (len(pulls) != 1 or blocked.mean() > .01
                or (gray[55:205, 325:445] < 45).mean() < .9
                or (gray[235:285, 360:440] > 135).mean() < .85):
            raise ValueError("Inconsistent laboratory wrist")
        # A blurred vertical bar can retain its dimensions. Confirm a
        # resolved edge across the straight section between its mounts.
        index, y, height = pulls[0]
        rows = y + np.arange(height // 3, 2 * height // 3)
        right = gray.shape[1] - 1 - (labels[rows, ::-1] == index).argmax(axis=1)
        if gray[rows, right - 2].mean() - gray[rows, right + 2].mean() < 80:
            raise ValueError("Unresolved laboratory pull edge")
    else:
        pulls = [(i, x, w) for i, (x, y, w, h, area) in enumerate(parts[1:], 1)
                 if 235 <= x <= 390 and 105 <= y <= 225 and 120 <= w <= 250
                 and 55 <= h <= 160 and w > 1.25 * h and 2400 <= area <= 10000]
        if len(pulls) != 1 or (gray[265:345, 315:535] < 45).mean() < .72:
            raise ValueError("Missing pull or dark gripper")
        # Check the unobstructed middle of the bar. It rises to the right
        # and has a sharp lower edge against the black drawer front.
        index, x, width = pulls[0]
        cols = x + np.arange(width // 4, 3 * width // 4)
        bar = labels[:, cols] == index
        bottom = len(gray) - 1 - bar[::-1].argmax(axis=0)
        thickness = bottom - bar.argmax(axis=0) + 1
        if (thickness.min() < 15 or thickness.max() > 45
                or not .08 < (bottom[0] - bottom[-1]) / len(cols) < .42
                or bottom.max() + 4 >= len(gray)
                or gray[bottom - 3, cols].mean() - gray[bottom + 4, cols].mean() < 90):
            raise ValueError("Unresolved drawer pull edge")
        # Match the wrist floor to both current shoulders in either order.
        floor = tile_color(wrist[:195], .025)
        for side in pair:
            visible = tile_color(side[len(side)//2:], .004)
            if np.max(abs(floor - visible)) > 14:
                raise ValueError("Inconsistent floor colour")


def parent_plate(router, obs, pair):
    """Both plate instructions and home postures coincide. Require positive room evidence."""
    images = [router.policy.rgb(v) for v in pair]
    room = router.lab_repair.recorded_room(images)
    molmo = room is not None and room[0] == "molmo"
    # At home the lower wrist image shows dark hardware in one rig and
    # a bright tabletop in the other. Veto a contradictory third view.
    if router.keys.WRIST in obs:
        wrist = router.policy.rgb(obs[router.keys.WRIST])
        level = wrist[235:, 205:420].mean()
        if np.ptp(wrist) < 24 or (level >= 60 if molmo else level < 90):
            raise ValueError("Inconsistent wrist and shoulders")
    if molmo:
        # Check the parent's fit before delegation. A blurred near shoulder
        # can preserve the outline but loses the sharp red edge.
        from lab_molmo_plate import outline, plate_fit
        cal = router.lab_repair.camera_pair(router.policy.CALIBRATION["plate_turn"]["shoulders"])
        plate_fit(list(zip(images[::-1] if room[1] else images, cal.values(), strict=True)))
        for image in images:
            x, y, w, h = cv2.boundingRect(outline(image).astype(np.int32))
            crop = image[max(0, y-5):y+h+5, x:x+w].astype(np.int16)
            redness = crop[:, :, 0] - crop[:, :, 1]
            if np.max(abs(np.diff(redness, axis=0))) < 20:
                raise ValueError("Unresolved plate edge")
    return molmo


def clear_dish(pair, swapped):
    # A spoon on the same dish can leave the fitted width, height and
    # broad red profile intact. Require a clear interior on EACH shoulder.
    from robolab_lab_rc8platerisk import controller as plate
    views = [plate.rgb(v) for v in (pair[::-1] if swapped else pair)]
    offsets = []
    for image, hand, hsv in zip(views, plate.HANDS, plate.worktop(views), strict=True):
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        cap = cv2.resize(gray, (640, 360))[:122, 300:405]
        _, score, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(cap, hand, cv2.TM_CCOEFF_NORMED))
        if score < .94:
            raise ValueError("Uncertain home silhouette")
        offsets.append((x, y))
        red = plate.red_mask(hsv)
        contours, _ = cv2.findContours(red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        rim = cv2.convexHull(max(contours, key=cv2.contourArea))
        inside = cv2.fillConvexPoly(np.zeros_like(red), rim, 1)
        # Ignore the outer three pixels where JPEG color bleed crosses the edge.
        center = cv2.erode(inside, np.ones((7, 7), np.uint8))
        if np.count_nonzero(center & (red == 0)) > 8:
            raise ValueError("Unconfirmed clear dish")
    if np.max(np.abs(np.subtract(*offsets))) > 2:
        raise ValueError("Inconsistent home projections")


def stable_setup(owner, pair, q, prompt):
    # Refit on request two, but do not switch between individually valid
    # layouts during the stationary hold. Test local as well as global change.
    grid = np.stack([cv2.resize(v, (128, 72), interpolation=cv2.INTER_AREA)
                     for v in pair]).astype(np.int16)
    if owner._reserve_setup is None:
        owner._reserve_setup = (grid, q.copy())
        return
    initial, home = owner._reserve_setup
    change = abs(grid - initial).reshape(2, 9, 8, 16, 8, 3).mean((2, 4, 5))
    if (np.max(abs(q - home)) > .035 or change.mean((1, 2)).max() > 5.
            or change.max() > (10. if prompt == DRAWER else 28.)):
        raise ValueError("Layout changed during setup")


def install(router, enabled=()):
    if not enabled:
        return
    if len(set(enabled)) != len(enabled) or set(enabled) - SUPPORTED or hasattr(router, "_reserve_prompts"):
        raise ValueError("Invalid or repeated reserve registration")
    previous, keys = router.infer, router.keys
    prompts = {router.normalize(p): p for p in enabled}
    if prompts.keys() & (router.ROUTES.keys() | router.review.entries.keys()):
        raise ValueError("Conflicting standard route")
    if PLATE in enabled:
        from robolab_lab_rc8platerisk import Session as PlateSession
        if router.policy.ROUTES.get(router.normalize(PLATE)) != "plate_turn":
            raise ValueError("Missing parent plate binding")

    # Populate only the planner lookup used inside StandardSession.advance.
    # No new prompt in ROUTES, which would shadow the existing LAB drawer.
    if set(enabled) - {PLATE}:
        import reserve_gate
        for text, prompt in prompts.items():
            if prompt != PLATE:
                labels = {"drawer"} if prompt == DRAWER else set()
                router.review.entries[text] = (reserve_gate, labels)

    def refuse(owner, obs):
        owner._lab_fallback = True
        return router.policy.original_infer(owner, obs)

    def infer(owner, obs):
        if getattr(owner, "_lab_fallback", False):
            return router.policy.original_infer(owner, obs)
        if getattr(owner, "_reserve_delegate", False):
            # Only intercept the laboratory drawer's second, still-at-home
            # request. Its parent owns all shoulder checks and motion.
            if getattr(owner, "_reserve_lab_hold", False):
                try:
                    pair, q, grip = _packet(router, obs)
                    if grip > .05 or np.max(abs(q - LAB_HOME)) > .05:
                        raise ValueError("Unexpected laboratory posture")
                    drawer_wrist(pair, obs, keys, True)
                except router.RECOVERABLE + (IndexError,):
                    return refuse(owner, obs)
                owner._reserve_lab_hold = False
            return previous(owner, obs)
        raw = obs.get(keys.PROMPT)
        text = router.normalize(raw) if isinstance(raw, str) else ""
        prompt = prompts.get(text)
        active = getattr(owner, "_reserve_instruction", None)
        first = active is None
        if first and prompt is None:
            owner._reserve_delegate = True
            return previous(owner, obs)
        if not first and prompt != active:
            return refuse(owner, obs)
        if first and (getattr(owner, "_queries", 0) or
                      any(getattr(owner, attr, None) is not None for attr in BUSY)):
            return refuse(owner, obs)

        try:
            pair, q, grip = _packet(router, obs)
            setup = first or owner._reserve_setup is not None
            if setup:
                if grip > .05:
                    raise ValueError("Closed at setup")
                lab = np.max(abs(q - LAB_HOME)) <= .05
                if prompt == PLATE:
                    if not lab:
                        raise ValueError("Unexpected arm posture")
                    if parent_plate(router, obs, pair):
                        if not first:
                            raise ValueError("Changed room")
                        owner._reserve_delegate = True
                elif prompt == DRAWER:
                    if first and lab:
                        # The parent requires its own stereo and handle fit.
                        owner._reserve_delegate = True
                        owner._reserve_lab_hold = True
                    elif np.max(abs(q - [0., -.74, .05, -2.23, 0., 1.46, .10])) > .12:
                        raise ValueError("Unexpected drawer posture")
                    drawer_wrist(pair, obs, keys, lab)
                elif np.max(abs(q - STUDIO_HOME)) > .05:
                    raise ValueError("Unexpected tabletop posture")
            if not getattr(owner, "_reserve_delegate", False):
                if first:
                    owner._reserve_setup = None
                if setup:
                    stable_setup(owner, pair, q, prompt)
                if prompt == PLATE:
                    session = PlateSession() if first else owner._plate_reserve
                    rows = session.advance(prompt, pair, q)
                    if setup:
                        clear_dish(pair, session.info["swapped"])
                else:
                    kind = "pick" if prompt == DRAWER else "cube"
                    session = router.StandardSession(dict(kind=kind, prompt=prompt)) if first else owner._standard
                    rows = session.advance(obs)
                if (rows.dtype != np.float32 or rows.ndim != 2 or rows.shape[1] != 8
                        or not 1 <= len(rows) <= (25 if prompt == DRAWER else 18)
                        or not np.isfinite(rows).all() or np.any(rows[:, :7] < router.policy.LOWER - .005)
                        or np.any(rows[:, :7] > router.policy.UPPER + .005)
                        or np.any(rows[:, 7] < 0) or np.any(rows[:, 7] > 1)):
                    raise ValueError("Invalid reserve command")
                if prompt == PLATE:
                    owner._plate_reserve = session
                else:
                    owner._standard = session
                if not first:
                    owner._reserve_setup = None
                owner._reserve_instruction = prompt
                owner._queries = getattr(owner, "_queries", 0) + 1
                return {keys.ACTION: rows}
        except router.RECOVERABLE + (IndexError, StopIteration, OSError):
            return refuse(owner, obs)
        return previous(owner, obs)

    router._reserve_prompts = frozenset(prompts)
    router.infer = infer
