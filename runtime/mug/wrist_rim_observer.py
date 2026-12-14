"""Experimental RoboLab red mug lip observer. NumPy only, no pose prior.

observe((left_rgb, right_rgb), wrist_rgb=None, tcp=None) takes synchronized
720x1280 uint8 RGB. TCP is measured root xyz metres + wxyz (controller format).
Returns a dict. On rejection only reason and zero confidence are returned.
On acceptance vectors are in robot root, lengths in metres. Confidence is
heuristic (higher is better), incompatible with controller distance scores.
Assumes supported, upright to moderately tilted mug on the preset table.
"""

import numpy as np

# The mesh opening is eccentric relative to the object origin. Fit the
# lip directly, without estimating handle yaw. The hull's outer edge is
# near 46 mm radius. Sample slightly inward on the red ridge at 43 mm.
_RIDGE = 0.043


def _rotation(q):
    w, x, y, z = np.asarray(q) / np.linalg.norm(q)
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + 2 * (w * k + k @ k)


def _camera(origin, q, focal):
    return np.asarray(origin), _rotation(q), 1280 * focal / 5.376


_SHOULDERS = (
    _camera([0.05, 0.57, 0.66], [-0.393, -0.195, 0.399, 0.805], 2.1),
    _camera([0.05, -0.57, 0.66], [0.805, 0.399, -0.195, -0.393], 2.1),
)


def _wrist(tcp):
    # root_R_base = root_R_eef @ inverse(base_R_eef), zero EEF offset.
    base = _rotation(tcp[3:]) @ _rotation([0.5, -0.5, 0.5, -0.5]).T
    p, r, f = _camera([0.011, -0.031, -0.074], [-0.420, 0.570, 0.576, -0.409], 2.8)
    return tcp[:3] + base @ p, base @ r, f


def _project(p, cam):
    origin, axes, f = cam
    x, y, z = np.moveaxis((p - origin) @ axes, -1, 0)
    uv = np.stack(
        (639.5 - f * x / np.minimum(z, -0.001), 359.5 + f * y / np.minimum(z, -0.001)),
        axis=-1,
    )
    return np.where((z < -0.001)[..., None], uv, -1.0)


def _maps(image):
    if image.shape != (720, 1280, 3) or image.dtype != np.uint8:
        raise ValueError("expected 720x1280 uint8 RGB")
    r, g, b = image.astype(np.int16).transpose(2, 0, 1)
    red = (r - g > 42) & (r - b > 38) & (g - b < 19)
    dark = (r < 94) & (g < 46) & (b < 48)
    return red, dark, r


def _sample(maps, uv):
    x, y = np.moveaxis(np.rint(uv).astype(int), -1, 0)
    valid = (x >= 0) & (x < 1280) & (y >= 0) & (y < 720)
    x, y = x.clip(0, 1279), y.clip(0, 719)
    return tuple(m[y, x] * valid for m in maps)


def _seeds(views):
    # Find potential lip neighbourhoods on the support-height grid.
    x, y = np.mgrid[0.27:0.695:0.008, -0.30:0.305:0.008].reshape(2, -1)
    centers = np.column_stack((x, y, np.full_like(x, 0.136)))
    offsets = np.mgrid[-24:25:4, -24:25:4].reshape(2, -1).T
    rank = np.zeros(len(x))
    for cam, maps in views[:2]:
        red, dark, _ = _sample(maps, _project(centers, cam)[:, None] + offsets)
        rank += red.mean(1) + 0.55 * dark.mean(1)
    return centers[rank.argsort()[-90:]]


def _geometry(params, count):
    center = params[:, :3]
    xy = params[:, 3:]
    axis = np.column_stack((xy, np.sqrt(1 - (xy * xy).sum(1))))
    u = np.cross(axis, [0.0, 1.0, 0.0])
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    t = np.arange(count) * 2 * np.pi / count
    radial = u[:, None] * np.cos(t[:, None]) + np.cross(axis, u)[:, None] * np.sin(
        t[:, None]
    )
    return center, axis, radial


def _score(params, views, count=32):
    c, a, b = _geometry(params, count)
    # Approximate support height from table, cup depth and foot radius.
    height = 0.050 + 0.080 * a[:, 2] + 0.034 * np.linalg.norm(a[:, :2], axis=1)
    score = -25 * np.abs(c[:, 2] - height)
    support = np.zeros(b.shape[:2])
    for index, (cam, maps) in enumerate(views):
        ray = cam[0] - c
        ray /= np.linalg.norm(ray, axis=1, keepdims=True)
        facing = (ray * a).sum(1)

        # Sample across the lip. A dark inner wall and a brighter red
        # ridge are stronger evidence than background colour alone.
        def at(radius, maps=maps, cam=cam):
            return _sample(maps, _project(c[:, None] + radius * b, cam))

        red, _, peak = at(_RIDGE)
        _, dark, inner = at(0.033)
        outside, _, outer = at(0.051)
        ridge = red & dark & (peak - inner > 38) & (peak > 94)
        visible = facing[:, None] > 0.32
        support += ridge * visible
        edge = (~outside) & (peak - outer > 12)
        weight = 1.0 if index < 2 else np.clip((ridge * visible).mean(1) * 6, 0, 1)
        score += weight * (
            red * 0.35 + red * edge * 0.45 + visible * ridge * (1.0 + 0.45 * edge)
        ).mean(1)
        # Two side generators disambiguate circles that project similarly
        # but lean in opposite directions. Allow missing sides.
        tangent = np.cross(ray, a)
        tangent /= np.maximum(1e-6, np.linalg.norm(tangent, axis=1, keepdims=True))
        side = c[:, None] - a[:, None] * np.array([0.018, 0.036, 0.055, 0.068])[:, None]
        for sign in (-1, 1):
            body = _sample(maps, _project(side + sign * 0.036 * tangent[:, None], cam))[
                0
            ]
            beyond = _sample(
                maps, _project(side + sign * 0.052 * tangent[:, None], cam)
            )[0]
            score += weight * 0.22 * (body * (1.0 - beyond * 0.8)).mean(1)
    return score, support


def _fit(views):
    # Search xyz and the horizontal components of the upward unit normal.
    # Retain earlier competitors even if refinement prunes their basin.
    seeds = _seeds(views)
    tilts = np.mgrid[-0.72:0.73:0.18, -0.72:0.73:0.18].reshape(2, -1).T
    tilts = tilts[np.linalg.norm(tilts, axis=1) < 0.76]
    p = np.column_stack(
        (np.repeat(seeds, len(tilts), 0), np.tile(tilts, (len(seeds), 1)))
    )
    history = []
    for step in (4, 2, 1, 0):
        scores, _ = _score(p, views)
        order = scores.argsort()[::-1]
        history.append((p, scores))
        if not step:
            candidates, values = (np.concatenate(group) for group in zip(*history))
            order = values.argsort()[::-1]
            return candidates[order], values[order]
        # Keep distinct alternatives through refinement.
        scale = np.array([0.001, 0.001, 0.001, 0.022, 0.022]) * step
        bins = np.round(p[order] / (scale * 2)).astype(int)
        ids = np.sort(np.unique(bins, axis=0, return_index=True)[1])[:90]
        delta = np.vstack(
            (np.zeros(5), np.random.default_rng(42).integers(-1, 2, (38, 5)))
        )
        p = (p[order[ids], None] + delta * scale).reshape(-1, 5)
        p = p[np.linalg.norm(p[:, 3:], axis=1) < 0.76]


def _segment(c, axis, radial, views):
    # Test the inner and outer finger neighbourhoods in the same view.
    # This is image clearance only. An unseen handle can still interfere.
    votes = np.zeros(len(radial))
    for cam, maps in views:
        ray = cam[0] - c
        if ray @ axis < 0.32 * np.linalg.norm(ray):
            continue

        def at(radius, maps=maps, cam=cam):
            return _sample(maps, _project(c + radius * radial, cam))

        red, _, peak = at(_RIDGE)
        _, dark, inner = at(0.033)
        _, deep, _ = at(0.026)
        outside, _, outer = at(0.059)
        votes += (
            red
            & dark
            & deep
            & (peak - inner > 38)
            & (peak > 94)
            & ~outside
            & (outer > 0)
            & (outer < 192)
        )

    # Five samples span 30 degrees, about 22 mm along the lip.
    window = np.stack([np.roll(votes, i) for i in range(-2, 3)])
    quality = np.where(window.min(0) > 0, window.mean(0) + radial[:, 2], -np.inf)
    if not np.isfinite(quality).any():
        return None
    j = quality.argmax()
    return radial[j], c + _RIDGE * radial[(j + np.arange(-2, 3)) % len(radial)]


def observe(shoulders, wrist_rgb=None, tcp=None):
    """Return center, upward axis, outward radial, five arc points and midpoint.

    segment runs along the visible ridge, rim_point is its midpoint, and
    radial is a proposed pinch direction in the opening plane. No TCP offset
    or insertion depth is applied. Coverage counts supported angular samples
    in any view. Margin is the score gap to a distinct sampled solution.
    Missing TCP disables the wrist. Check reason before using any geometry.
    """

    def reject(reason):
        return {"reason": reason, "confidence": 0.0}

    if len(shoulders) != 2 or any(im is None for im in shoulders):
        return reject("need ordered left and right shoulders")
    views = [(cam, _maps(im)) for cam, im in zip(_SHOULDERS, shoulders)]
    if wrist_rgb is not None and tcp is not None:
        tcp = np.asarray(tcp, dtype=float)
        if (
            tcp.shape != (7,)
            or not np.isfinite(tcp).all()
            or np.linalg.norm(tcp[3:]) < 1e-6
        ):
            return reject("invalid measured TCP")
        views.append((_wrist(tcp), _maps(wrist_rgb)))

    p, scores = _fit(views)
    c, a, b = _geometry(p[:1], 48)
    center, axis, radial = c[0], a[0], b[0]
    _, support = _score(p[:1], views, 48)
    coverage = np.mean(support[0] > 0)
    if coverage < 0.375 or scores[0] < 1.7:
        return reject("insufficient visible opening")
    distinct = (np.linalg.norm(p[:, :3] - center, axis=1) > 0.012) | (
        np.linalg.norm(p[:, 3:] - axis[:2], axis=1) > 0.25
    )
    margin = scores[0] - scores[distinct].max(initial=-np.inf)
    if margin < 0.10:
        return reject("ambiguous center or tilt")
    arc = _segment(center, axis, radial, views)
    if arc is None:
        return reject("no clear continuous arc")
    outward, segment = arc
    confidence = min(1.0, coverage / 0.75, margin / 0.35, scores[0] / 3.0)
    return {
        "reason": None,
        "confidence": float(confidence),
        "center": center,
        "axis": axis,
        "radial": outward,
        "segment": segment,
        "rim_point": segment[2],
        "coverage": float(coverage),
        "margin": float(margin),
    }
