"""Bindings for camera-qualified opt-ins. The base router owns all other sessions."""
import cv2
import numpy as np


def tabletop(session, review, planner, prompt, ordered):
    from robolab_rc8pairs import controller as cans
    if prompt != cans.PACK:
        return review.tabletop(planner, prompt, ordered)
    # The validated shared matcher needs visible wood for a low soup can,
    # or the supporting carton and a third can for the raised layout.
    info, path = cans.plan(prompt, ordered)
    items = tuple(info["items"])
    if items != getattr(session, "_cans", items):
        raise ValueError("Can layout changed during setup")
    session._cans = items
    if items == ("soup", "meat", "blue"):
        # Keep the original three-can controller and all its checks.
        return review.tabletop(planner, prompt, ordered)
    if items != ("soup", "blue"):
        raise ValueError("Unknown can arrangement")
    return path


def camera(value):
    if isinstance(value, bytes):
        value = cv2.imdecode(np.frombuffer(value, np.uint8), cv2.IMREAD_COLOR)
    if (not isinstance(value, np.ndarray) or value.dtype != np.uint8
            or value.shape not in ((360,640,3), (352,624,3), (720,1280,3))):
        raise ValueError("Invalid camera")
    return value


def utensil_profile(image):
    """Measure the silhouette along its principal axis, starting at the red handle."""
    h, s, v = cv2.split(cv2.cvtColor(image, cv2.COLOR_RGB2HSV))
    red = ((h < 14) | (h > 165)) & (s > 70) & (v > 33)
    dark = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) < 190
    _, labels, stats, _ = cv2.connectedComponentsWithStats(dark.astype(np.uint8))
    profiles = []
    for j, (x, y, w, height, area) in enumerate(stats[1:], 1):
        if not (x > 90 and y > 115 and x+w < 535 and y+height < 349
                and 50 < area < 1800 and 30 <= max(w, height) < 100):
            continue
        rows, cols = np.where(labels == j)
        handle = red[rows, cols]
        if handle.sum() < 18:
            continue
        points = np.column_stack((cols, rows))
        along = points @ np.linalg.svd(points-points.mean(0), full_matrices=False)[2][0]
        if along[handle].mean() > along.mean():
            along = -along
        t = (along-along.min()) / np.ptp(along)
        if t[handle].mean() >= .45:
            continue
        widths = np.histogram(t, bins=10, range=(0., 1.))[0]
        shaft = widths[1:4].mean()
        if shaft > 0:
            profiles.append((widths[6]/shaft, widths[7:9].mean()/shaft))
    if len(profiles) != 1:
        raise ValueError("No unique utensil outline")
    return profiles[0]


def check_utensil(skill, pair):
    # A red handle and a matching receptacle alone are ambiguous. Check
    # the neck of a fork in both projections, or a broad spoon bowl in
    # the near view with a non-tapering head in the other projection.
    necks, heads = zip(*(utensil_profile(im) for im in pair))
    if skill == "middle_fork" and max(necks) >= .7:
        raise ValueError("Fork neck unresolved")
    if skill == "spoon_sequence" and (max(heads) < 1.6 or min(heads) < .9):
        raise ValueError("Spoon bowl unresolved")


def install(router, *, card, cans, transfers, spoon, sessions):
    prompts = set()
    labs = set()
    if card:
        from standard_objects import controller
        text = controller.prompts["card"]
        if text in router.review.entries or router.ROUTES[text]["kind"] != "pick":
            raise ValueError("Card binding conflict")
        router.review.entries[text] = (controller, {"card"})
        prompts.add(text)
    if cans:
        from robolab_rc8pairs import controller
        text = router.normalize(controller.PACK)
        if router.review.entries[text][0].__name__ != "robolab_canned.canned":
            raise ValueError("Missing prior three-can route")
        prompts.add(text)
    if transfers:
        import molmo_rc8pairs
        molmo_rc8pairs.install(transfers)
        labs.update(molmo_rc8pairs.PROMPTS[name] for name in transfers)
    if spoon:
        import lab_rc8spoon
        lab_rc8spoon.install()
        labs.add(lab_rc8spoon.PROMPT)
    previous = router.infer
    robo = {router.normalize(prompt) for prompt in sessions}
    if sessions:
        from robolab_lab_rc8pairs import rc7
        run_session = rc7.bind(router, enabled=sessions)
    if (labs & robo or (labs | robo) & router.ROUTES.keys()
            or len(robo) != len(sessions)):
        raise ValueError("Overlapping registration")
    prompts.update(labs | robo)
    keys = router.keys

    def refuse(owner, obs):
        owner._lab_fallback = True
        return router.policy.original_infer(owner, obs)

    def infer(owner, obs):
        if getattr(owner, "_lab_fallback", False):
            return router.policy.original_infer(owner, obs)
        active = getattr(owner, "_expanded_prompt", None)
        raw = obs.get(keys.PROMPT)
        text = router.normalize(raw) if isinstance(raw, str) else ""
        if active is None:
            if text not in prompts:
                return previous(owner, obs)
            if getattr(owner, "_queries", 0) or any(
                    getattr(owner, field, None) is not None for field in
                    ("_standard", "_native_route", "_lab_operator", "_drawer_session", "_review_instruction")):
                return refuse(owner, obs)
        elif active != text:
            return refuse(owner, obs)
        try:
            q = np.asarray(obs[keys.JOINT_POSITION])
            g = np.asarray(obs[keys.GRIPPER_POSITION])
            if (q.dtype.kind not in "iuf" or q.shape not in ((7,), (1,7))
                    or not np.isfinite(q).all() or np.any(q < router.policy.LOWER-.005)
                    or np.any(q > router.policy.UPPER+.005) or g.dtype.kind not in "iuf"
                    or g.size != 1 or not np.isfinite(g).all() or not -.05 <= g.item() <= 1.05):
                raise ValueError("Invalid arm or gripper packet")
            a, b = [camera(obs[k]) for k in router.CAMERAS]
            if a.shape != b.shape or np.array_equal(a,b):
                raise ValueError("Invalid shoulder pair")
            if text in labs or keys.WRIST in obs:
                camera(obs[keys.WRIST])
            if active is None and text in labs:
                skill = router.policy.ROUTES[text]
                if skill in ("middle_fork", "spoon_sequence"):
                    check_utensil(skill, [router.policy.rgb(obs[k]) for k in router.CAMERAS])
            owner._expanded_prompt = text
        except router.RECOVERABLE + (IndexError,):
            return refuse(owner, obs)
        # Each specialist performs its own stereo test before its first reply.
        # The lab adapter delegates a refused start to the prior guarded router.
        return (run_session if text in robo else previous)(owner, obs)

    router.infer = infer
