"""Private, explicitly enabled MolmoSpaces tabletop marker turn."""
import cv2
import numpy as np

PROMPT = "turn the marker to the right"
TABLE = .750
norm = np.linalg.norm


def require(ok, why):
    if not ok:
        raise ValueError(why)


def silhouette(rgb, side):
    """Directed cap-to-tail line. The cap projects to opposite ends in the shoulders."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    # Search only the visible upper-left tabletop or its projection in the wrist.
    x0, x1, y0, y1 = ((150, 282, 218, 304), (214, 326, 190, 253),
                      (495, 624, 0, 153))[side]
    region = gray[y0:y1, x0:x1]
    mask = ((region < (155 if side == 0 else 183)) & (np.ptp(rgb[y0:y1, x0:x1], axis=2) < 38))
    mask = cv2.morphologyEx(mask.astype('uint8'), cv2.MORPH_CLOSE, np.ones((3, 3), 'uint8'))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    choices = []
    for i, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if x <= 0 or y <= 0 or x+w >= mask.shape[1] or y+h >= mask.shape[0] or area < 38:
            continue
        v, u = np.where(labels == i)
        pts = np.c_[u, v]
        mean = pts.mean(0)
        _, s, axes = np.linalg.svd(pts-mean, full_matrices=False)
        axis = axes[0] * np.sign(axes[0] @ ((-1, 0), (1, 0), (0, 1))[side])
        along = (pts-mean) @ axis
        lo, hi = np.percentile(along, [1, 99])
        length = hi-lo+1
        width = area / length
        if not (s[0] > 2.45*s[1] and
                ((side == 0 and 24 < length < 46 and 4 < width < 13 and -.69 < axis[1] < -.08)
                 or (side == 1 and 14 < length < 32 and 2.2 < width < 8 and -.62 < axis[1] < -.06)
                 or (side == 2 and 54 < length < 100 and 7 < width < 25 and axis[1] > .94))):
            continue
        values = region[v, u]
        cap = values[along < lo + .22*length]
        tail = values[along > hi - .22*length]
        # A uniformly dark rod or an undirected barrel is insufficient.
        if np.median(cap) > 61 or np.median(tail) < np.median(cap)+12:
            continue
        choices.append(mean+[x0, y0]+np.outer([lo, hi], axis))
    require(len(choices) == 1, f"ambiguous marker in view {side}")
    return choices[0]


def plane_points(image, model, pixels):
    h, w = image.shape[:2]
    focal = h/(2*np.tan(np.deg2rad(model['vertical_fov_deg'])/2))
    basis = model['camera_to_world']
    rays = np.c_[pixels-[(w-1)/2, (h-1)/2], [focal]*2] @ basis[:3, :3].T
    require(np.all(rays[:, 2] < -1), 'invalid view rays')
    return (basis[:3, 3] + (TABLE+.011-basis[2, 3])*rays/rays[:, 2:])[:, :2]


def locate(op, reverse, settings):
    from lab_start_geometry import camera_pair
    from lab_skills import project
    views = op.shoulder_images[::-1] if reverse else op.shoulder_images
    models = list(camera_pair(op.calibration).values())
    spans = [plane_points(im, cam, silhouette(im, i))
             for i, (im, cam) in enumerate(zip(views, models, strict=True))]
    wrist = op.wrist_image
    mount = dict(camera_to_world=op.site() @ np.array(settings['wrist_mount']),
                 vertical_fov_deg=settings['wrist_fov'])
    spans.append(plane_points(wrist, mount, silhouette(wrist, 2)))
    centers = np.mean(spans, axis=1)
    vectors = np.diff(spans, axis=1)[:, 0]
    lengths = norm(vectors, axis=1)
    axes = vectors/lengths[:, None]
    center = centers[:2].mean(0)
    require(norm(centers[0]-centers[1]) < .026 and norm(centers[2]-center) < .036
            and np.all((.080 < lengths) & (lengths < .157))
            and np.min(axes @ axes.T) > .927 and np.min(axes[:, 0]) > .90,
            'inconsistent marker geometry')
    require(.54 < center[0] < .65 and .275 < center[1] < .388, 'outside pickup region')
    axis = axes.mean(0)
    axis /= norm(axis)
    # Inspect the disk swept by the fingers and barrel. Mask only the
    # projected barrel and its anti-aliased edge in each individual view.
    grid = np.stack(np.meshgrid(*([np.arange(-.085, .086, .003)]*2)), -1).reshape(-1, 2)
    grid = grid[norm(grid, axis=1) < .085]+center
    for i, (im, cam) in enumerate(zip(views, models, strict=True)):
        uv = np.rint(project(np.c_[grid, np.full(len(grid), TABLE+.011)], im, cam)).astype(int)
        uv = np.unique(uv, axis=0)
        ends = project(np.c_[spans[i], [.761, .761]], im, cam)
        a, b = ends
        d = b-a
        near = a+np.outer(np.clip((uv-a) @ d/(d@d), 0., 1.), d)
        uv = uv[norm(uv-near, axis=1) > (6.0 if i == 0 else 4.)]
        colors = im[uv[:, 1], uv[:, 0]]
        require(len(uv) > 85 and np.mean((np.ptp(colors, axis=1) > 35)
                | (colors.mean(1) < 145)) < .018, 'occupied turn area')
    print("Marker fit", centers.round(4).tolist(), lengths.round(4).tolist(),
          round(float(np.degrees(np.arctan2(axis[1], axis[0]))), 2), flush=True)
    return center, axis


def settle_open(op, seat_row, check_seat):
    """Keep the commanded joints fixed until the measured fingers have opened."""
    from lab_carry import ease

    # The last loaded row has had only one tick to take effect at the
    # next query. Reissue it, never latch the q of a still-moving arm.
    # A late sample can already be at target. Always confirm on a new one.
    partial = float(seat_row[7])
    previous = op.measured_grip
    check_seat()
    require(.53 < previous < .736, 'unexpected release travel')
    for _ in range(3):
        yield seat_row[None, :].copy()
        check_seat()
        measured = op.measured_grip
        require(.53 < measured <= previous+.008, 'release stalled or reversed')
        if abs(measured-partial) < .015:
            break
        previous = measured
    require(.53 < measured < .66 and abs(measured-partial) < .015, 'opening obstructed')
    print('Marker released', round(measured, 5), flush=True)

    # Open at the same pose, then require two consecutive observations
    # near the full-open stop. Neither a delay nor a commanded zero is
    # evidence of clearance. Every retry is a stationary open command.
    op.grip = 0.
    opening = np.tile(seat_row, (13, 1))
    opening[:, 7] = [partial*(1.-ease(i/7)) for i in range(len(opening))]
    yield opening
    previous = None
    for i in range(4):
        check_seat()
        measured = op.measured_grip
        require(measured < .09, 'opening incomplete')
        if (previous is not None and max(abs(previous), abs(measured)) < .015
                and abs(measured-previous) < .006):
            print('Marker open', round(previous, 5), round(measured, 5), flush=True)
            return
        previous = measured
        if i < 3:
            yield opening[-1:].copy()
    raise ValueError('opening did not stabilize')


def turn(op, order, settings, initial):
    from scipy.spatial.transform import Rotation
    from lab_marker_geometry import _support_height
    from lab_carry import trajectory, travel, ease

    # Wait for a second observation before moving. An unstable reset, a
    # camera swap or an instruction change permanently defers this session.
    op.grip = op.measured_grip
    yield op.hold()
    center, axis = locate(op, order, settings)
    require(norm(initial[0]-center) < .009 and axis @ initial[1] > .995
            and op.measured_grip < .06, 'marker or hand moved during reset')
    rotation = op.down_rotation(np.r_[-axis[1], axis[0], 0.])
    op.grip = 0.

    def plan(path):
        cmd = trajectory(op, path)
        require(cmd is not None, 'infeasible arm path')
        return cmd

    def check(goal, rot, tol=.005):
        pose = op.site()
        require(norm(pose[:3, 3]-goal) < tol and norm(pose[:3, :3]-rot) < .035
                and not op.ik_fail_run, 'arm position uncertain')

    pose = op.site()
    start, r0 = pose[:3, 3], pose[:3, :3]
    hover = np.r_[center, TABLE+.17]
    spin = Rotation.from_matrix(rotation @ r0.T).as_rotvec()
    approach = plan([(start+t*(hover-start), Rotation.from_rotvec(t*spin).as_matrix() @ r0)
                     for t in travel(32, 6)])
    op.motion_started = True
    yield approach
    check(hover, rotation, .009)
    depth = op.site()[2, 3] - op.finger_bottom()
    above = np.r_[center, TABLE+depth+.025]
    yield plan([(hover+t*(above-hover), rotation) for t in travel(16)])
    support = yield from _support_height(op, center, rotation, depth)
    require(support is not None, 'support unconfirmed')

    # Raise the fingers as they lengthen. The approach to contact ends
    # slightly open. Preflight the complete loaded motion from this pose.
    pick = np.r_[center, support+.023]
    pose = op.site()[:3, 3]
    travel_in = travel(18, 4)
    cmd = plan([(pose+(pick-pose)*min(1., 1.4*t+.12), rotation) for t in travel_in])
    op.grip = .70
    cmd[:, 7] = op.grip*travel_in
    yield cmd
    check(pick, rotation, .003)
    require(.66 < op.measured_grip < .736 and .001 < op.finger_bottom()-support < .008,
            'unexpected finger gap')

    # A light pinch, a vertical lift, and one clockwise quarter turn around
    # the observed midpoint. Keep the loaded interval in one action chunk
    # so request latency cannot extend the squeeze. Compensate for small
    # downward slip in the fingers, then unload at fixed XY.
    path = []
    angles = -.5*np.pi*travel(19, 4)
    for i in range(32):
        a = angles[np.clip(i-5, 0, len(angles)-1)]
        c, s = np.cos(a), np.sin(a)
        r = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ rotation
        # Brake above the table, then seat the barrel slowly. Its height
        # in the pads varies by about half a millimeter after rotation.
        dz = (.036*ease((i-3)/7) - .0335*ease((i-16)/8)
              - .00185*ease((i-24)/4))
        path.append((pick+[0., 0., dz], r))
    cmd = plan(path)
    cmd[:, 7] = np.interp(np.arange(32), [0, 1, 2, 28, 29, 30, 31],
                          [.742, .762, .774, .774, .769, .758, .60])
    op.grip = float(cmd[-1, 7])
    yield cmd
    seat, r = path[-1]
    yield from settle_open(op, cmd[-1], lambda: check(seat, r, .004))
    yield plan([(seat+[0., 0., .110*ease(i/14)], r) for i in range(17)])
    check(seat+[0., 0., .110], r, .004)
    require(op.measured_grip < .09, 'opening incomplete')
    while True:
        yield op.hold()


def install(router, *, enabled=False):
    """Call after other route installers. Disabled unless explicitly opted in."""
    if enabled is False:
        return
    require(enabled is True and PROMPT not in router.ROUTES and PROMPT not in router.policy.ROUTES
            and not getattr(router, '_marker_right_installed', False), 'conflicting marker route')
    from lab_start_geometry import ARM_Z
    previous = router.infer
    keys = router.keys
    settings = router.policy.CALIBRATION['marker_beside']

    def infer(owner, obs):
        text = router.normalize(obs.get(keys.PROMPT, ''))
        session = getattr(owner, '_marker_right', None)
        if session is None and text != PROMPT:
            return previous(owner, obs)
        if getattr(owner, '_lab_fallback', False):
            return router.policy.original_infer(owner, obs)
        try:
            require(text == PROMPT, 'instruction changed')
            if session is None:
                require(not getattr(owner, '_queries', 0) and all(getattr(owner, name, None) is None
                        for name in ('_lab_operator', '_native_route', '_standard', '_drawer_session',
                                     '_review_instruction', '_expanded_prompt', '_rc8pairs_session', '_cup_blue')),
                        'late marker request')
                op = router.policy.ObservationOperator(settings)
                op.base[2, 3] = ARM_Z
            else:
                op, order, program = session
            require(np.shape(obs[keys.JOINT_POSITION]) in ((7,), (1, 7))
                    and np.size(obs[keys.GRIPPER_POSITION]) == 1, "invalid arm shape")
            for name in (keys.EXTERIOR, keys.EXTERIOR_2, keys.WRIST):
                im = obs[name]
                if isinstance(im, bytes) and im:
                    im = cv2.imdecode(np.frombuffer(im, np.uint8), cv2.IMREAD_COLOR)
                require(isinstance(im, np.ndarray) and im.dtype == np.uint8
                        and im.shape == (360, 640, 3), 'invalid camera format')
            op.update(obs)
            require(-.01 <= op.measured_grip <= 1.01 and np.ptp(op.wrist_image) > 30
                    and (op.q >= router.policy.LOWER).all() and (op.q <= router.policy.UPPER).all(),
                    'invalid arm or wrist')
            room = router.lab_repair.recorded_room(op.shoulder_images)
            require(room and room[0] == 'molmo', 'unknown room')
            if session is None:
                order = room[1]
                require(op.measured_grip < .06 and op.site()[2, 3] > TABLE+.35
                        and norm(op.site()[:3, 3]-[.493, -.057, 1.234]) < .025,
                        'not at reset')
                program = turn(op, order, settings, locate(op, order, settings))
                owner._marker_right = op, order, program
            require(order == room[1], "shoulders changed")
            action = next(program)
            require(np.isfinite(action).all() and 1 <= len(action) <= 32, 'invalid command')
            owner._queries += 1
            return {keys.ACTION: action}
        except router.RECOVERABLE + (IndexError, StopIteration) as exc:
            owner._lab_fallback = True
            print("Marker defer", str(exc)[:96], flush=True)
            return router.policy.original_infer(owner, obs)

    router.infer = infer
    router._marker_right_installed = True
