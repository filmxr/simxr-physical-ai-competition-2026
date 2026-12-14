"""RoboLab plate only. Preserve the existing same-instruction Molmo handler."""
import cv2
import numpy as np

from rc8_drawers_pack import LAB_HOME, _packet
from robolab_lab_rc8platerisk import Session
from robolab_lab_rc8platerisk.controller import PLATE

BUSY = ("_standard", "_native_route", "_lab_operator", "_drawer_session", "_review_instruction",
        "_expanded_prompt", "_drawer_pack_session", "_cup_blue", "_rc8pairs_session", "_more_skill",
        "_reserve_instruction", "_book_session", "_box_stack", "_rc8marker_session")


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
        if molmo:
            from lab_molmo_plate import wrist_matches
        if np.ptp(wrist) < 24 or (not wrist_matches(images, room[1], wrist) if molmo else level < 90):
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


def stable_setup(session, pair, q):
    # Refit on request two, but do not switch between individually valid
    # layouts during the stationary hold. Test local as well as global change.
    grid = np.stack([cv2.resize(v, (128, 72), interpolation=cv2.INTER_AREA)
                     for v in pair]).astype(np.int16)
    if session.setup is None:
        session.setup = (grid, q.copy())
        return
    initial, home = session.setup
    change = abs(grid - initial).reshape(2, 9, 8, 16, 8, 3).mean((2, 4, 5))
    if (np.max(abs(q - home)) > .035 or change.mean((1, 2)).max() > 5.
            or change.max() > 28.):
        raise ValueError("Layout changed during setup")


def install(router):
    previous, keys = router.infer, router.keys
    text = router.normalize(PLATE)
    if (getattr(router, "_robolab_plate_installed", False)
            or text in getattr(router, "_reserve_prompts", ())
            or text in router.ROUTES or text in router.review.entries
            or router.policy.ROUTES.get(text) != "plate_turn"):
        raise ValueError("Missing or conflicting plate binding")

    def refuse(owner, obs):
        owner._lab_fallback = True
        return router.policy.original_infer(owner, obs)

    def infer(owner, obs):
        if getattr(owner, "_robolab_plate_delegate", False):
            return previous(owner, obs)
        session = getattr(owner, "_robolab_plate_session", None)
        raw = obs.get(keys.PROMPT)
        match = isinstance(raw, str) and router.normalize(raw) == text
        if session is None and not match:
            owner._robolab_plate_delegate = True
            return previous(owner, obs)
        if not match or getattr(owner, "_lab_fallback", False):
            return refuse(owner, obs)
        try:
            first = session is None
            if first and (getattr(owner, "_queries", 0) or any(
                    getattr(owner, field, None) is not None for field in BUSY)):
                raise ValueError("Late plate selection")
            pair, q, grip = _packet(router, obs)
            setup = first or session.program is None
            if setup:
                if grip > .05 or np.max(abs(q - LAB_HOME)) > .05:
                    raise ValueError("Unexpected home posture")
                if parent_plate(router, obs, pair):
                    if not first:
                        raise ValueError("Room changed")
                    owner._robolab_plate_delegate = True
                else:
                    if first:
                        session = Session()
                        session.setup = None
                    stable_setup(session, pair, q)
            if session is not None:
                rows = session.advance(PLATE, pair, q)
                if setup:
                    clear_dish(pair, session.info["swapped"])
                    if not first:
                        session.setup = None
                if (rows.dtype != np.float32 or rows.ndim != 2 or rows.shape[1] != 8
                        or not 1 <= len(rows) <= 18 or not np.isfinite(rows).all()
                        or np.any(rows[:, :7] < router.policy.LOWER - .005)
                        or np.any(rows[:, :7] > router.policy.UPPER + .005)
                        or not np.isin(rows[:, 7], (0., 1.)).all()):
                    raise ValueError("Invalid plate reply")
                owner._robolab_plate_session = session
                owner._queries = getattr(owner, "_queries", 0) + 1
                return {keys.ACTION: rows}
        except router.RECOVERABLE + (IndexError, StopIteration, OSError):
            return refuse(owner, obs)
        # Keep parent inference outside the specialist's recovery boundary.
        return previous(owner, obs)

    router._robolab_plate_installed = True
    router.infer = infer
