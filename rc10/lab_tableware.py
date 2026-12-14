"""Opt-in housekeeping programs for the calibrated MolmoSpaces camera router."""
import cv2
import numpy as np

PROMPTS = {
    "cup": "put the knife in the cup",
    "drawer": "put the knife in the drawer",
}
SKILLS = {"cup": "knife", "drawer": "tableware_middle"}


def check_profile(views, center, axis):
    """Distinguish a flat strip from a spoon or fork with the same color tag."""
    from lab_skills import project
    # Project transverse samples past the color transition. The far shoulder
    # foreshortens the strip, so require continuity there and width on the near side.
    line = center + np.arange(.065, .141, .005)[:, None] * axis
    line[:, 2] = .757
    for im, camera in views:
        uv = project(line, im, camera)
        delta = uv[-1] - uv[0]
        length = np.linalg.norm(delta)
        if length < 12:
            raise ValueError("short projection")
        normal = delta[::-1] * [-1, 1] / length
        grid = uv[:, None] + np.arange(-10, 11)[None, :, None] * normal
        gray = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
        values = cv2.remap(gray, grid.astype('f'), None, cv2.INTER_LINEAR)
        # A pale prop on a white bench has a lower contrast shadow. Estimate
        # the threshold from both margins and the darkest part of each slice.
        minimum = np.median(values.min(axis=1))
        background = max(np.median(values[:, :2]), np.median(values[:, -2:]))
        if background - minimum < 26:
            raise ValueError("unresolved tabletop contrast")
        threshold = 105 if minimum < 95 else .5 * (minimum + background)
        widths = np.sum(values < threshold, axis=1)
        if np.count_nonzero(widths[:5]) < 4 or np.median(widths) < 1:
            raise ValueError("incomplete silhouette")
        if length >= 22 and (np.median(widths[:5]) < 3 or np.median(widths[5:]) > 11):
            # A pale strip on white can have a narrow midtone core after JPEG.
            # Accept a continuous outer edge only if both width bounds still hold.
            edge = np.sum(values < background - .20 * (background - minimum), axis=1)
            if (minimum < 110 or background < 225 or np.median(widths[:5]) >= 3
                    or np.min(edge[:5]) < 3 or np.max(edge) > 11 or np.ptp(edge) > 6):
                raise ValueError("inconsistent silhouette")


def guard(router, chosen):
    """Bind the instruction at the first request. The router rechecks room and order."""
    previous = router.infer
    texts = {PROMPTS[k] for k in chosen.values()}
    keys = router.keys

    def infer(owner, obs):
        text = router.normalize(obs.get(keys.PROMPT, ""))
        bound = getattr(owner, "_tableware_prompt", None)
        if bound is None and text not in texts:
            return previous(owner, obs)
        if getattr(owner, "_lab_fallback", False):
            return router.policy.original_infer(owner, obs)
        try:
            if bound is None:
                if getattr(owner, "_queries", 0) or any(
                        getattr(owner, field, None) is not None
                        for field in ("_lab_operator", "_native_route", "_standard", "_drawer_session")):
                    raise ValueError("late selection")
                owner._tableware_prompt = text
            elif bound != text:
                raise ValueError("instruction changed")
            q = np.asarray(obs[keys.JOINT_POSITION])
            g = np.asarray(obs[keys.GRIPPER_POSITION])
            if (q.shape not in ((7,), (1, 7)) or not np.isfinite(q).all()
                    or g.size != 1 or not -.05 <= g.item() <= 1.05):
                raise ValueError("invalid arm observation")
            if not getattr(getattr(owner, "_lab_operator", None), "motion_started", False):
                wrist = router.policy.rgb(obs[keys.WRIST])
                if np.ptp(wrist) < 24 or g.item() > .08:
                    raise ValueError("invalid initial wrist view or grip")
        except router.RECOVERABLE + (IndexError,):
            owner._lab_fallback = True
            return router.policy.original_infer(owner, obs)
        return previous(owner, obs)

    router.infer = infer


def locate(op, place, *, report=True):
    from lab_remaining_vision import ordered, strip, cup
    from lab_drawer_geometry import drawer_front

    views = ordered(op)
    center, axis = strip(views)
    if place == "cup":
        goal = cup(views)
        from lab_cup_rim import locate_rim
        frames = dict(zip(op.calibration, (image for image, _ in views), strict=True))
        rim, info = locate_rim(frames, op.calibration, goal[:2])
        if rim is None or np.linalg.norm(rim - goal[:2]) > .016 or abs(info['height_m'] - .830) > .019:
            raise ValueError("unconfirmed rim")
        goal = np.r_[rim, .830]
        if np.linalg.norm(center - goal) < .20:
            raise ValueError("cup too close to source")
    else:
        front = drawer_front([im for im, _ in views], op.calibration, False, middle=True)
        if front is None:
            raise ValueError("no open middle drawer")
        goal, out = front
        if (center - goal) @ out < .115 or out[1] < .85:
            raise ValueError("source behind front")
    check_profile(views, center, axis)
    if report:
        print("Tableware fit", place, center.round(5), axis.round(5), goal.round(5), flush=True)
    return views, axis, goal if place == "cup" else front


def clear_front(op, front, axis):
    """Cross above the cabinet before aligning the wrist over the open table."""
    from lab_remaining_motion import move, UP
    from scipy.spatial.transform import Rotation
    handle, out = front
    current = op.site()
    down = op.down_rotation(np.cross(UP, axis))
    waypoint = handle + .090 * out + .238 * UP
    yield from move(op, waypoint, current[:3, :3], stride=.019)
    rot = op.site()[:3, :3]
    change = Rotation.from_matrix(down @ rot.T).as_rotvec()
    steps = max(2, int(np.ceil(np.linalg.norm(change) / .075)))
    for fraction in np.linspace(0., 1., steps + 1)[1:]:
        yield from op.step(waypoint, Rotation.from_rotvec(fraction * change).as_matrix() @ rot)
        if np.linalg.norm(op.site()[:3, 3] - waypoint) > .016:
            raise ValueError("cabinet clearance lost")
    yield from move(op, waypoint, down)


def _cup_frame(op, settings):
    """Select a known tabletop using three stereo heights before any action."""
    from lab_remaining_vision import ordered, strip, cup
    from lab_cup_rim import locate_rim

    views = ordered(op)
    source, _ = strip(views)
    body = cup(views)
    frames = dict(zip(op.calibration, (image for image, _ in views), strict=True))
    center, info = locate_rim(frames, op.calibration, body[:2])
    if (center is None or info["gap_m"] > .016
            or np.linalg.norm(center - body[:2]) > .016):
        raise ValueError("cup stereo mismatch")
    # These are observed silhouette heights, not the physical rim target.
    # The upper support is the 15 mm band used by lab_marker_geometry.
    # Neither a high rim alone nor interpolation selects a different plane.
    heights = np.array([source[2], body[2], info["height_m"]])
    residual = heights - [.760, .794, .834]
    candidates = [dz for dz in (0., .015)
                  if np.all(np.abs(residual - dz) <= [.007, .006, .006])]
    if len(candidates) != 1:
        raise ValueError("inconsistent table and cup heights")
    dz, = candidates
    print("Cup stereo mm", (1000*heights).round(2).tolist(), "support offset mm", 1000*dz, flush=True)
    if not dz:
        return settings

    # Change coordinates only on this operator. All projections, FK and IK
    # then use the same local table plane, including the inherited transfer.
    cameras = {}
    for key, camera in op.calibration.items():
        pose = np.array(camera["camera_to_world"], copy=True)
        pose[2, 3] -= dz
        cameras[key] = dict(camera, camera_to_world=pose)
    op.base = op.base.copy()
    op.base[2, 3] -= dz
    op.calibration = cameras
    op._cup_upper = True
    op._cup_height = info['height_m'] - dz
    op._cup_reference = _cup_reference(ordered(op), np.r_[center, .830])
    return dict(settings, shoulders=cameras)


def _check_cup(op, rim, grip):
    from lab_cup_rim import locate_rim
    from lab_remaining_vision import ordered
    from lab_remaining_motion import held
    held(op)
    views = ordered(op)
    frames = dict(zip(op.calibration, (image for image, _ in views), strict=True))
    center, info = locate_rim(frames, op.calibration, rim[:2])
    if (op.ik_fail_run or abs(op.measured_grip-grip) > .02 or center is None
            or np.linalg.norm(center-rim[:2]) > .005
            or abs(info['height_m']-rim[2]) > .010):
        raise ValueError("cup or grasp changed during correction")
    return views, center, info


def _center_or_return(op, goal, pos, rim):
    """If the optional correction stalls, reacquire the checked insertion."""
    from lab_remaining_motion import move
    rot = pos[:3,:3]
    grip = op.measured_grip
    samples = []
    try:
        for action in move(op, goal, rot, stride=.005, tol=.0025):
            yield action
            samples.append((op.site()[:3,3], op.measured_grip, op.ik_fail_run))
        return False
    except ValueError as exc:
        if len(samples) != 64 or not str(exc).startswith("pose residual "):
            raise
        xyz = np.array([s[0] for s in samples])
        start = pos[:3,3]
        if (any(ik or abs(g-grip) > .02 for _, g, ik in samples)
                or np.linalg.norm(op.site()[:3,:3]-rot) >= .055
                or np.linalg.norm(np.ptp(xyz[-6:],axis=0)) > .001
                or np.linalg.norm(start[:2]-rim[:2]) > .010
                or np.max(np.linalg.norm(xyz[:,:2]-rim[:2],axis=1)) > .010
                or not goal[2]+.0025 < xyz[-1,2] < start[2]-.005):
            raise
    _check_cup(op, rim, grip)
    # Back out only as far as the original guarded release. Never replay a
    # buffered opening command against a different measured arm position.
    for action in move(op, start, rot, stride=.005, tol=.0025, limit=16):
        yield action
        _check_cup(op, rim, grip)
    return True



def _short_approach(op, pos, rim):
    """Descend into the original fine-centering band with the grasp secured."""
    from lab_remaining_motion import move
    grip = op.measured_grip
    clear = _last_clear(op, rim, grip)
    target = rim + [0., 0., .097]
    target[:2] += .5 * (pos[:2, 3] - rim[:2])
    # Switch directly to the upright descent once the measured hand
    # reaches its approach line. Avoid translating back across this line
    # to the midpoint and losing the clear shoulder in the process.
    forward = pos[:2, 2]
    landing = rim + [0., 0., .098]
    landing[:2] -= .008 * forward / np.linalg.norm(forward)
    op.grip = 1.
    print("Cup short approach mm", (1000*target).round(2).tolist(), flush=True)
    for action in move(op, target, pos[:3, :3], stride=.005, tol=.0025, limit=16):
        yield action
        clear = _last_clear(op, rim, grip)
        if np.linalg.norm(op.site()[:3,3] - landing) < .0025:
            break
    current = op.site()
    delta = current[:3, 3] - rim
    if np.linalg.norm(delta[:2]) > .010 or not .059 < delta[2] <= .100:
        raise ValueError("cup approach not centered")
    return current, clear


def _foot_edges(roi, x, bottom, radius, lo, top):
    """Measure the two small-view flanks and foot across the bright table.

    Use luma below the wrist. The colour channels have lower spatial
    resolution in JPEG and a dark foreground biases their integrated area.
    Interpolate the midpoint of each measured foreground/background step.
    """
    gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY).astype(float)
    def edge(lines, positions):
        outside = lines[:, :2].mean(1)
        inside = lines[:, -2:].mean(1)
        if np.any(outside-inside < 70.) or np.any(outside < 140.):
            raise ValueError("cup base contrast lost")
        mid = .5*(outside+inside)
        dark = lines < mid[:,None]
        if np.any(dark[:,0]) or not dark[:,-1].all() or np.any(dark[:,:-1] & ~dark[:,1:]):
            raise ValueError("ambiguous base edge")
        k = dark.argmax(1)
        i = np.arange(len(lines))
        light = lines[i,k-1]
        alpha = (light-mid)/(light-lines[i,k])
        return positions[k-1] + alpha*(positions[k]-positions[k-1])
    # Follow the bottom fifth of the same walls, clear of the projected
    # arm. Measure at least four independent rows and both sides.
    rows = np.arange(round(bottom)-max(4,round(.4*radius))+1,round(bottom)+1)
    lateral = np.arange(round(1.25*radius), round(.35*radius)-1, -1)
    both = []
    for sign in (-1,1):
        col = round(x)+sign*lateral
        both.append(edge(gray[np.ix_(rows-top,col-lo)],col))
    foot = np.arange(round(x-.40*radius),round(x+.40*radius)+1)
    vertical = np.arange(round(bottom)+6,round(bottom)-4,-1)
    base = edge(gray[np.ix_(vertical-top,foot-lo)].T,vertical)
    return np.stack(both,axis=1),base


def _rim_view(view, rim, *, far=False):
    """Observe the upper arc and the lower silhouette independently in one camera."""
    from lab_skills import project
    image, camera = view
    if image.shape != (352, 624, 3):
        raise ValueError(f"unexpected cup image size {image.shape}")

    # Reproject the circular lip in the calibrated horizontal plane. Use
    # only the upper envelope, where the blue/background transition is real.
    theta = np.linspace(0., 2*np.pi, 360, endpoint=False)
    ring = rim + .040*np.c_[np.cos(theta), np.sin(theta), np.zeros_like(theta)]
    uv = project(ring, image, camera)
    left, right = uv[:, 0].min(), uv[:, 0].max()
    radius = (right-left)/2
    probes = np.r_[rim[None], rim + .001*np.eye(3)]
    p = project(probes, image, camera)
    x, y = p[0]
    bottom = project((rim-[0., 0., .080])[None], image, camera)[0, 1]
    if (not 9 < radius < 21 or not 16 < bottom-y < 40 or
            not 40 < x < 600 or not 24 < y < 300):
        raise ValueError("cup outside calibrated region")
    lo = int(np.floor(left))-6
    top = int(uv[:, 1].min())-5
    roi = image[top:round(bottom)+10, lo:int(np.ceil(right))+7]
    h, s, v = cv2.split(cv2.cvtColor(roi, cv2.COLOR_RGB2HSV))
    blue = (h >= 90) & (h <= 139) & (s >= 75) & (v >= 38)
    # The moving wrist can create tiny detached JPEG chroma islands.
    # Require the rim to belong to the same component as the lower wall.
    count, labels, stats, _ = cv2.connectedComponentsWithStats(blue.astype(np.uint8))
    body_id = labels[round(y+.75*(bottom-y))-top, round(x)-lo]
    if (not body_id or stats[body_id, cv2.CC_STAT_AREA] < 1.7*radius**2
            or any(stats[j, cv2.CC_STAT_AREA] >= 10 for j in range(1, count) if j != body_id)):
        raise ValueError("ambiguous blue cup")
    blue = labels == body_id
    # Continuous blue confidence reduces JPEG quantization at the boundaries.
    b = roi[:, :, 2].astype(float) - roi[:, :, 0]
    soft = np.clip((b-15)/30., 0., 1.) * np.clip((s.astype(float)-30)/85., 0., 1.)
    soft *= (h >= 90) & (h <= 139)
    rows = np.arange(round(y+.66*(bottom-y)), round(y+.90*(bottom-y)))
    middle = round(x)-lo
    body = soft[rows-top]
    sides = np.stack((middle - body[:, :middle].sum(1),
                      middle + body[:, middle:].sum(1)), axis=1) + lo - .5
    foot = np.arange(round(x-.47*radius), round(x+.47*radius)+1)
    first = rows[0]
    base = first-.5 + soft[first-top:, foot-lo].sum(0)
    if far:
        sides,base = _foot_edges(roi,x,bottom,radius,lo,top)
    cols = np.arange(int(np.ceil(left)), int(np.floor(right))+1)
    projected = np.min(np.where(abs(uv[:, 0,None]-cols) <= .51,
                                uv[:, 1,None], np.inf), axis=0)
    line = blue[:, cols-lo]
    edge = np.where(line.any(0), line.argmax(0)+top, np.inf)
    error = edge - projected
    visible = np.abs(error) <= 1.65
    # Saturation is relative to luminance. At the dark wrist a very weak
    # JPEG chroma fringe can cross the HSV cut several rows too early.
    # Estimate fractional coverage from absolute blue excess. Interpolate
    # the half-contrast crossing between adjacent pixel centres, requiring
    # a continuous rise into the connected cup. This never adds arc votes.
    chroma = b[:, cols-lo]
    core = np.median(b[blue])
    if core <= 30.:
        raise ValueError("cup colour unresolved")
    half = .5*core
    region = (chroma >= half) & line
    lower = np.maximum(1, region.argmax(0))
    k = np.arange(len(cols))
    low, high = chroma[lower-1,k], chroma[lower,k]
    valid = (region.any(0) & (low < half) & (high-low > 0) &
             region[np.minimum(len(line)-1,lower+1), k])
    fraction = (half-low)/np.maximum(1., high-low)
    crossing = np.where(valid, top+lower-1+fraction-projected, np.nan)
    fringe = error < -2.
    if fringe.any():
        # A dark, nearly neutral foreground must actually meet a weak
        # boundary. Reject successive blue edges and bright protrusions.
        for j in np.flatnonzero(fringe):
            r, c = int(edge[j])-top, cols[j]-lo
            above = roi[max(0,r-2):r,c-1:c+2]
            if (r < 2 or above.max() >= 85 or np.ptp(above,axis=2).max() >= 30
                    or chroma[r,j] >= half or not valid[j]
                    or not line[r:lower[j]+1,j].all()
                    or np.any(np.diff(chroma[r:lower[j]+1,j]) <= 0)
                    or abs(crossing[j]) > 1.65):
                raise ValueError("unresolved cup foreground")
            error[j] = crossing[j]
    # A missing edge alone cannot establish occlusion. Look for an
    # achromatic foreground covering the nominal blue region.
    band = np.arange(round(y)-1,round(y)+3)-top
    band_s = s[np.ix_(band, cols-lo)]
    band_v = v[np.ix_(band, cols-lo)]
    blocked = ((band_s < 65) & (band_v < 85)).mean(0) >= .5
    belt = blue[round(y)-top:round(y)-top+5]
    if not belt.any(1).all():
        raise ValueError("cup band lost")
    margins = np.array([np.median(belt.argmax(1)) + lo - left,
                        right - (lo + belt.shape[1]-1 - np.median(belt[:, ::-1].argmax(1)))])
    if (np.max(np.diff(sides, axis=1)) > 2.1*radius or
            np.min(np.diff(sides, axis=1)) < 1.15*radius or
            np.max(abs(base-bottom)) > .42*radius or np.min(error) < -2.):
        raise ValueError("cup silhouette inconsistent")
    foot_ring = project(rim + .030*np.c_[np.cos(theta), np.sin(theta), np.zeros_like(theta)]
                        - [0., 0., .080], image, camera)
    foot_error = float(base.mean() - foot_ring[:, 1].max())
    return dict(foot_error=foot_error, sides=sides, base=base, error=error, visible=visible, blocked=blocked,
                crossing=crossing, fringe=fringe,
                jac=(p[1:]-p[0]).T, margins=margins, radius=radius)


def _rim_pair(views, rim):
    near, far = (_rim_view(v, rim, far=bool(i)) for i,v in enumerate(views))
    if not near['radius'] > 1.45*far['radius']:
        raise ValueError("unresolved cup view order")
    return near, far


def _rim_shift(reference, now):
    """Fit relative motion from the visible lower walls and foot, in mm."""
    shifts = []
    for old, new in zip(reference, now, strict=True):
        repaired = new['fringe']
        if repaired.any():
            residual = new['crossing'][repaired]-old['crossing'][repaired]
            if (not np.isfinite(residual).all() or np.max(abs(residual)) > .50
                    or not (old['visible'] | old['fringe'])[repaired].all()):
                raise ValueError("cup foreground changed since clear fix")
        side = new['sides'] - old['sides']
        foot = new['base'] - old['base']
        # Never let opposing edge errors cancel out in a centre estimate.
        if (np.max(abs(side.mean(0))) > .18 or abs(foot.mean()) > .16
                or np.quantile(abs(side), .90) > .50 or np.quantile(abs(foot), .90) > .45):
            raise ValueError("cup wall or foot changed")
        shifts.append([side.mean(), foot.mean()])
    jac = np.vstack([v['jac'] for v in reference])
    delta = np.asarray(shifts).ravel()
    # The shoulders have different baselines. Independently solve the
    # tabletop displacement, then require agreement with the 3D solution.
    horizontal = np.linalg.solve(jac[::2, :2], delta[::2])
    xyz = np.linalg.lstsq(jac, delta, rcond=None)[0]
    if (np.linalg.norm(xyz) > .60 or np.linalg.norm(horizontal) > .60
            or np.linalg.norm(horizontal-xyz[:2]) > .50
            or np.max(abs(jac @ xyz - delta)) > .20):
        raise ValueError("cup motion or inconsistent views")
    return xyz


def _visible_rim(reference, now):
    """Require a registered arc in each image, including the exposed extrema."""
    counts = []
    for i, (old, new) in enumerate(zip(reference, now, strict=True)):
        seen = new['visible'] & old['visible']
        diff = new['error'][seen] - old['error'][seen]
        # The near image must show both extremities. The farther shoulder
        # must retain a contiguous piece of the right lip and its side wall.
        margins = new['margins'][i:]
        if (not np.any(np.convolve(seen[-7:].astype(int), [1, 1, 1], 'valid') == 3)
                or (not i and (seen.mean() < .68 or seen[:7].sum() < 3))
                or np.max(abs(margins)) > 2.
                or np.max(abs(margins - old['margins'][i:])) > 1.
                or np.mean(abs(diff)) > (.50 if not i else .85)
                or np.max(abs(diff)) > 2.):
            raise ValueError("visible cup arc inconsistent")
        counts.append(int(seen.sum()))
    return counts


def _cup_reference(views, rim):
    reference = _rim_pair(views, rim)
    if any(v['fringe'].any() or v['visible'].mean() < .80 or np.max(abs(v['margins'])) > 2.
           or abs(np.median(v['error'])) > .85 or abs(v['foot_error']) > 2.
           or v['blocked'].any() for v in reference):
        raise ValueError("clear rim pair required")
    return reference


def _last_clear(op, rim, grip):
    """Freeze a recent bilateral fix. Never update it from a censored fit."""
    views, center, info = _check_cup(op, rim, grip)
    now = _rim_pair(views, rim)
    xyz = _rim_shift(op._cup_reference, now)
    previous = getattr(op, '_cup_last_pair', None)
    if any(v['fringe'].any() for v in now):
        if previous is None or now[0]['fringe'].any():
            raise ValueError("missing independent rim evidence")
        _rim_shift(previous, now)
        print("Cup subpixel", now[1]['crossing'][now[1]['fringe']].round(4).tolist(), flush=True)
    counts = _visible_rim(op._cup_reference, now)
    if (np.linalg.norm(center-rim[:2]) > .002 or info['gap_m'] > .010
            or abs(info['height_m'] - op._cup_height) > .003
            or max(abs(now[1]['margins'])) > 2.
            or min(counts[0]/len(now[0]['visible']), counts[1]/len(now[1]['visible'])) < .60):
        raise ValueError("no recent clear stereo fix")
    print("Cup clear", counts, "shift mm", xyz.round(3).tolist(), flush=True)
    op._cup_last_pair = now
    return now, center.copy()


def _verify_rim(op, rim, clear, *, final):
    from lab_remaining_vision import ordered
    from lab_cup_rim import locate_rim
    views = ordered(op)
    now = _rim_pair(views, rim)
    before, last = clear
    counts = _visible_rim(op._cup_reference, now)
    entry_shift = _rim_shift(op._cup_reference, now)
    shift = _rim_shift(before, now)
    estimate = last + shift[:2]/1000
    near, far = now
    if near['fringe'].any() or (far['fringe'].any() and
                              (final or counts[1] < .60*len(far['visible']))):
        raise ValueError("unresolved occluded cup edge")
    if far['fringe'].any():
        _rim_shift(op._cup_last_pair, now)
    op._cup_last_pair = now
    if (np.linalg.norm(estimate-rim[:2]) > .0025 or
            np.linalg.norm(estimate-rim[:2]-entry_shift[:2]/1000) > .002):
        raise ValueError("last clear rim disagrees with entry")
    if not final:
        return
    frames = dict(zip(op.calibration, (image for image, _ in views), strict=True))
    center, info = locate_rim(frames, op.calibration, rim[:2])
    if center is not None:
        if (np.linalg.norm(center-estimate) > .0025 or info['gap_m'] > .010
                or abs(info['height_m']-op._cup_height) > .003):
            raise ValueError("contradictory stereo fix")
    else:
        # Only the measured one-sided censoring pattern explains a bad raw
        # ray gap. An absent cup, both edges missing or unexplained loss veto.
        dark = far['blocked'] & ~far['visible']
        if (info.get('gap_m', 0.) <= .025 or near['blocked'].any()
                or dark[:10].sum() < 7 or far['visible'].mean() > .45
                or far['margins'][0] < .8*far['radius']
                or before[1]['blocked'].sum() >= dark.sum()):
            raise ValueError("unexplained cup occlusion")
    print("Cup verified", counts, "dark", [int(v['blocked'].sum()) for v in now],
          "ray gap mm", round(1000*info['gap_m'], 3), "shift mm", shift.round(3).tolist(),
          "estimate mm", (1000*estimate).round(3).tolist(), flush=True)


def _guarded_center(op, goal, pos, rim, clear, approach):
    from lab_remaining_motion import held
    from scipy.spatial.transform import Rotation
    initial = pos[:3, :3]
    # Keep the lower end near the axis of the cup. The upright strip sits
    # forward of the site in the fingertips. Bias the wrist back along its
    # approach, retaining both the 10 mm site guard and room at the sides.
    direction = initial[:2, 2].copy()
    direction /= np.linalg.norm(direction)
    if (initial[2,0] < .995 or abs(initial[2,1]) > .01 or
            not .045 < -initial[2,2] < .085 or
            np.dot(pos[:2,3]-rim[:2],direction) >= 0.):
        raise ValueError("uncertain seating axis")
    # Balance a nominal 4 mm offset over a 105 mm unsupported length.
    # The wrist turns about its closing axis by less than two degrees.
    correction = np.arctan2(.004,.105) - np.arctan2(-initial[2,2],initial[2,0])
    upright = Rotation.from_rotvec(-correction*initial[:,1]).as_matrix() @ initial
    if np.linalg.norm(upright-initial) >= .055:
        raise ValueError("excessive seating correction")
    goal[:2] = rim[:2] - .008*direction
    # Blend nominal held reach with the deviation of the inherited
    # RGB-guided insertion from its nominal 105 mm site clearance.
    # Reserve 4 mm for the floor in an 80 mm cup.
    reach = .140 + .5*(approach-.105)
    goal[2] = rim[2] + reach - .076
    # Keep the cap to the left of the exposed lip. At 300 mm standoff,
    # 0.024 rad of yaw moves it about 7 mm. A small roll about the
    # approach axis keeps the last joint away from the lower limit.
    def attitude(fraction):
        return (Rotation.from_rotvec([0.,0.,-.024*fraction]).as_matrix()
                @ upright @ Rotation.from_rotvec([0.,0.,.045*fraction]).as_matrix())
    rot = attitude(1.)
    def descend():
        for j in range(11):
            current = op.site()
            delta = goal-current[:3,3]
            gap = np.linalg.norm(delta)
            if gap < .0009 and np.linalg.norm(current[:3,:3]-rot) < .01:
                return
            target_rot = attitude(min(1.,.5*j))
            if np.linalg.norm(current[:3,:3]-target_rot) >= .055:
                raise ValueError("seating orientation lost")
            yield from op.step(current[:3,3]+delta*min(1.,.005/max(gap,1.e-7)),target_rot)
        raise ValueError("seating did not converge")
    grip = op.measured_grip
    steps = 0
    print("Cup seat", (1000*goal).round(3).tolist(), "pitch delta", round(float(correction),5), flush=True)
    for holding in (False, True):
        actions = op.wait(4, rot) if holding else descend()
        i = -1
        for i, action in enumerate(actions):
            if op.ik_fail_run or op.grip != 1.:
                raise ValueError("unsecured centering")
            yield action
            held(op)
            steps += 1
            pose = op.site()
            if (steps > 15 or op.ik_fail_run or abs(op.measured_grip-grip) > .02
                    or np.linalg.norm(pose[:3,:3]-attitude(min(1.,.5*(steps-1)))) >= .055
                    or np.linalg.norm(pose[:2, 3]-rim[:2]) > .010
                    or not .059 < pose[2, 3]-rim[2] <= .100
                    or (holding and (np.linalg.norm(pose[:3, 3]-goal) >= .001
                                     or np.linalg.norm(pose[:3, :3]-rot) >= .01))):
                raise ValueError("centering lost before release")
            _verify_rim(op, rim, clear, final=holding and i == 3)
        if holding and i != 3:
            raise ValueError("incomplete cup hold")
    return rot


def _withdraw(op, goal, rot, rim):
    """Open in place and clear the rim horizontally before lifting."""
    from lab_remaining_motion import move, UP
    opening = 0.
    op.grip = opening
    for action in op.wait(4, rot):
        yield action
        pose = op.site()
        if (op.ik_fail_run or np.linalg.norm(pose[:3, 3]-goal) >= .0025
                or np.linalg.norm(pose[:3, :3]-rot) >= .055):
            raise ValueError("lost position during opening")
        if op.measured_grip < .30:
            break
    else:
        raise ValueError("opening unconfirmed")
    back = goal - .058*rot[:,2]
    yield from move(op, back, rot, stride=.014)
    yield from move(op, back + .110*UP, rot, stride=.014)
    return {"phase": "released"}


def store_in_cup(op, routine, rim):
    """Keep the original RGB transfer through insertion. Finish at the support band."""
    from lab_remaining_motion import UP, move, held
    closed = False
    first = True
    while True:
        if not first and not op.motion_started:
            _, _, current = locate(op, "cup", report=False)
            if np.linalg.norm(current - rim) > .010:
                raise ValueError("cup moved before transfer")
        first = False
        try:
            cmd = next(routine)
        except StopIteration as end:
            return end.value
        if closed and op.grip < .9:
            # Judge clearance from the measured wrist and the observed rim.
            # The original transfer already has a guarded shallow release.
            # Preserve it when there is too much travel for a fine correction.
            held(op)
            pos = op.site()
            offset = pos[:3, 3] - rim
            if np.linalg.norm(offset[:2]) > .034 or not .059 < offset[2] < .148:
                raise ValueError("unconfirmed insertion")
            # A shallow release tipped the raised cup. For a small, well
            # aligned gap, first approach the normal centering band.
            short = (getattr(op, "_cup_upper", False) and .100 < offset[2] <= .110
                     and np.linalg.norm(offset[:2]) <= .016)
            if getattr(op, "_cup_upper", False) and not short:
                raise ValueError("raised cup outside verified approach")
            if short:
                routine.close()
                approach = float(offset[2])
                pos, clear = yield from _short_approach(op, pos, rim)
                offset = pos[:3, 3] - rim
            if offset[2] > .100:
                print("Tableware release inherited", round(float(offset[2]), 5), flush=True)
                yield cmd
                return (yield from routine)
            print("Tableware release centered", round(float(offset[2]), 5), flush=True)
            if not short:
                routine.close()
            break
        closed = closed or op.grip > .95
        yield cmd

    op.grip = 1.
    goal = pos[:3, 3].copy()
    # Recenter the wrist over the verified rim before the last descent.
    # This leaves the released prop room to lean without wedging across the cup.
    goal[:2] = rim[:2] + .10 * offset[:2]
    goal[2] = min(goal[2], rim[2] + .066)
    rot = pos[:3, :3]
    if short:
        rot = yield from _guarded_center(op, goal, pos, rim, clear, approach)
        return (yield from _withdraw(op, goal, rot, rim))
    else:
        initial_grip = op.measured_grip
        restored = yield from _center_or_return(op, goal, pos, rim)
        held(op)
        yield from op.wait(4, rot)
    if restored:
        goal = pos[:3, 3].copy()
        _check_cup(op, rim, initial_grip)
        pose = op.site()
        if (np.linalg.norm(pose[:3, 3]-goal) >= .0025
                or np.linalg.norm(pose[:3, :3]-rot) >= .055
                or not .059 < pose[2, 3]-rim[2] < .148):
            raise ValueError("original insertion not restored")
    for opening in (.78, .68, .54, .30, 0.):
        op.grip = opening
        yield from op.wait(3, rot)
    yield from op.wait(12, rot)
    yield from move(op, goal + .110 * UP, rot, stride=.014)
    return {"phase": "released"}


def install(router, enabled=()):
    """Add only explicitly selected programs. Keep existing handlers intact."""
    names = tuple(enabled)
    if not names:
        return
    if len(set(names)) != len(names) or not set(names) <= PROMPTS.keys():
        raise ValueError("unknown or repeated tableware route")
    policy, repair = router.policy, router.lab_repair
    chosen = {SKILLS[k]: k for k in names}
    for skill, place in chosen.items():
        text = PROMPTS[place]
        if (skill in repair.MOLMO_SKILLS or text in router.ROUTES or
                policy.ROUTES.get(text, skill) != skill or
                any(k != text and v == skill for k, v in policy.ROUTES.items())):
            raise ValueError("tableware route conflict")
    previous = repair.previous_program

    def transfers(op, skill, settings):
        if skill not in chosen:
            return (yield from previous(op, skill, settings))
        try:
            place = chosen[skill]
            if place == "cup":
                settings = _cup_frame(op, settings)
            views, axis, receiver = locate(op, place)
            if place == "cup":
                return (yield from store_in_cup(op, previous(op, skill, settings), receiver))
            from lab_remaining_motion import middle
            yield from clear_front(op, receiver, axis)
            return (yield from middle(op, views, "middle_fork"))
        except (ValueError, ArithmeticError, cv2.error, np.linalg.LinAlgError) as error:
            op.request_flux = True
            return {"phase": str(error)}

    for skill, place in chosen.items():
        policy.ROUTES[PROMPTS[place]] = skill
        policy.CALIBRATION.setdefault(skill, policy.CALIBRATION["marker_beside"])
    repair.previous_program = transfers
    repair.MOLMO_SKILLS = repair.MOLMO_SKILLS.union(chosen)
    guard(router, chosen)
