"""Admit one book regrasp from consistent home views and measured robot inputs."""
import cv2
import numpy as np

from robolab_lab_rc8bookregrasp import LOWER, UPPER, Session, rc7, vision
from robolab_lab_rc8bookregrasp.book import BOOK

HOME = np.array([-.029, -.267, -.052, -1.645, -.054, 1.579, .089])
ACTIVE = ("_standard", "_lab_operator", "_native_route", "_drawer_session",
          "_review_instruction", "_expanded_prompt", "_rc8pairs_session",
          "_drawer_pack_session", "_cup_blue", "_more_skill", "_box_stack",
          "_rc8marker_session")


def edge(crop, axis, sign, minimum):
    """Locate a wall or lip in a strip perpendicular to the edge."""
    line = crop.mean((axis, 2))
    diff = sign * (line[3:] - line[:-3])
    peak = int(diff.argmax())
    if diff[peak] < minimum:
        raise ValueError("Weak box edge")
    return peak + 2


def cool_box(far, near, face, front, side):
    """Require matching exposures and blue-cover shading in both interiors."""
    level = face.mean()
    if not (195 < level < 210 and 30 < front.mean() - level < 35
            and 16 < level - side.mean() < 22):
        return False
    # The lip hides the cover from both shoulders. Compare the red channel
    # on the shaded inner walls with nearby surfaces in the same camera.
    # An empty box or one with a small object has much less falloff.
    far_drop = face[..., 0].mean() - far[196:205, 438:475, 0].mean()
    reference = (front[..., 0].mean() + near[260:280, 540:570, 0].mean()) * .5
    near_drop = reference - near[250:296, 485:515, 0].mean()
    return 12 < far_drop < 18 and 15.5 < near_drop < 20


def setup(pair, wrist):
    (far, near), reverse = vision.ordered(pair)
    scores = [cv2.matchTemplate(cv2.cvtColor(im[:122, 300:405], cv2.COLOR_RGB2GRAY),
                                ref, cv2.TM_CCOEFF_NORMED).max()
              for im, ref in zip((far, near), vision.HOME)]
    if min(scores) < .94 or abs(scores[0] - scores[1]) > .014:
        raise ValueError("Incompatible hand projections")

    # Check the unadjusted box faces against the side wall in the wrist.
    # A different object in the same kind of box can be invisible from above
    # the table edge. Require both the exposure and edge contrasts to agree.
    face = far[214:249, 400:480]
    front = near[310:355, 350:550]
    side = wrist[15:80, 62:90]
    inside = near[260:286, 350:447].mean((0, 1))
    warm = inside[0] > inside[1]
    # Keep the relative test independent of the bright profile's cutoff.
    # Auto-exposure can cross it between the two home observations.
    cool = not warm and cool_box(far, near, face, front, side)
    if warm:
        valid = (180 < face.mean() < 198 and 226 < front.mean() < 232
                 and 148 < side.mean() < 173)
    else:
        valid = (206 < face.mean() < 224 and 236 < front.mean() < 250
                 and 184 < side.mean() < 210)
    if not (valid or cool) or face.std() > 10 or front.std() > 10 or side.std() > 18:
        raise ValueError("Inconsistent box lighting")
    left = 330 + edge(far[197:225, 330:375], 0, -1, 15)
    if cool:
        # Averaging the whole slanted edge blurs its step. Require both
        # halves at full contrast and check the direction of the slope.
        upper = 472 + edge(far[218:234, 472:520], 0, 1, 18)
        lower = 472 + edge(far[234:250, 472:520], 0, 1, 18)
        if not 1 <= upper - lower <= 5:
            raise ValueError("Inconsistent wall slope")
        right = (upper + lower) // 2
    else:
        right = 472 + edge(far[218:250, 472:520], 0, 1, 18)
    corner = 278 + edge(near[262:294, 278:320], 0, -1, 53 if warm else 13)
    rim = 280 + edge(near[280:318, 343:460], 1, 1, 11)
    if not (134 <= right-left <= 153 and 291 <= corner <= 313 and 192 <= right-rim <= 203):
        raise ValueError("Inconsistent box geometry")
    return reverse, warm, right, rim, cool


def advance(k, obs, session):
    q = np.asarray(obs[k.JOINT_POSITION])
    grip = np.asarray(obs[k.GRIPPER_POSITION])
    if (q.dtype.kind not in "iuf" or q.shape not in ((7,), (1, 7)) or not np.isfinite(q).all()
            or np.any(q < LOWER) or np.any(q > UPPER) or grip.dtype.kind not in "iuf"
            or grip.size != 1 or not -.05 <= grip.item() <= 1.05):
        raise ValueError("Invalid measured arm or gripper")
    images = [obs[key] for key in (k.EXTERIOR, k.EXTERIOR_2)]
    if all(isinstance(im, np.ndarray) for im in images) and images[0].shape != images[1].shape:
        raise ValueError("Inconsistent resolutions")
    pair = vision.rgb_pair(images)
    if np.array_equal(*pair):
        raise ValueError("Duplicate shoulders")
    wrist = obs.get(k.WRIST)
    if wrist is not None:
        wrist = vision.rgb640(wrist)
        if np.ptp(wrist) < 12 or any(np.array_equal(wrist, im) for im in pair):
            raise ValueError("Invalid wrist")
    preparing = session.program is None
    if preparing:
        if wrist is None or grip.item() > .05 or np.max(abs(q-HOME)) > .035:
            raise ValueError("Missing home observation")
        geometry = setup(pair, wrist)
        if session.anchor is not None and geometry != session.geometry:
            raise ValueError("Changed box during setup")
        session.geometry = geometry
    reverse, warm, right, rim, _ = session.geometry
    # Compensate a slight red cast in the pale interior only for the two
    # planning observations. The cover and regrasp feedback stay unmodified.
    if preparing and warm:
        pair = tuple(cv2.add(im, (-2, 0, 2, 0)) for im in pair)
    rows = session.advance(BOOK, pair, q, wrist=wrist, grip=grip)
    if preparing:
        # Local projection of cover translation onto two independent edges.
        # Reject splices between nearby layouts even with matching lighting.
        dx = session.info["center"][0] - .414
        if (reverse != session.info["swapped"] or abs(right - (500 - 500*dx)) > 3
                or abs(rim - (300 - 330*dx)) > 2.5):
            raise ValueError("Box and cover positions disagree")
    if (rows.dtype != np.float32 or rows.ndim != 2 or rows.shape[1] != 8
            or not 1 <= len(rows) <= 18 or not np.isfinite(rows).all()
            or np.any(rows[:, :7] < LOWER) or np.any(rows[:, :7] > UPPER)
            or not np.isin(rows[:, 7], (0., 1.)).all()):
        raise ValueError("Invalid book command")
    return rows


def install(router):
    previous, k = router.infer, router.keys
    text = rc7.normalize(BOOK)
    if getattr(router, "_book_installed", False) or text in router.ROUTES or text in router.policy.ROUTES:
        raise ValueError("Book route conflict")

    def refuse(owner, obs):
        owner._book_session = None
        owner._book_retired = owner._lab_fallback = True
        return router.policy.original_infer(owner, obs)

    def infer(owner, obs):
        session = getattr(owner, "_book_session", None)
        if getattr(owner, "_book_retired", False):
            return refuse(owner, obs)
        try:
            prompt = obs.get(k.PROMPT)
            matches = rc7.normalize(prompt) == text
        except Exception:
            return refuse(owner, obs)
        if session is None and not matches:
            if not isinstance(prompt, str) or not prompt.strip():
                return refuse(owner, obs)
            return previous(owner, obs)
        if not matches or getattr(owner, "_lab_fallback", False):
            return refuse(owner, obs)
        if session is None:
            if getattr(owner, "_queries", 0) or any(getattr(owner, a, None) is not None for a in ACTIVE):
                return refuse(owner, obs)
            session = Session()
        try:
            rows = advance(k, obs, session)
        except Exception:
            # Retire even a partially advanced generator. The inherited model
            # call stays outside the specialist's recovery boundary.
            return refuse(owner, obs)
        owner._book_session = session
        owner._queries = getattr(owner, "_queries", 0) + 1
        return {k.ACTION: rows}

    router._book_installed = True
    router.infer = infer
