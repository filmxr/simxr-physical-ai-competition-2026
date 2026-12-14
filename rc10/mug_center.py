"""Opt-in camera-only transfer of one upright handled mug on a clear LAB table."""
import cv2
import numpy as np
from scipy.optimize import least_squares

from lab_start_geometry import ARM_Z, camera_pair, recorded_room, _molmo_base
from lab_skills import project
from lab_remaining_motion import move
from lab_molmo_vision import TABLE, UP, triangulate

PROMPT = "place the mug at the center of the table"
norm = np.linalg.norm
theta = np.arange(48) * (np.pi / 24)
RING = np.column_stack((np.cos(theta), np.sin(theta), np.zeros_like(theta)))


def ordered(op):
    pair = op.shoulder_images
    return list(zip(pair[::-1] if op.reverse_images else pair, op.calibration.values(), strict=True))


def tabletop(views):
    """Back-project the visible near, far and side edges onto the calibrated support."""
    edges = []
    for side, (rgb, camera) in enumerate(views):
        h, w = rgb.shape[:2]
        bright = rgb.min(axis=2) > 168
        pose = np.asarray(camera['camera_to_world'])
        f = h / (2 * np.tan(np.deg2rad(camera['vertical_fov_deg']) / 2))

        def edge(u, v, axis):
            rays = np.c_[u - (w-1)/2, v - (h-1)/2, np.full(len(v), f)] @ pose[:3, :3].T
            coord = pose[axis, 3] + (TABLE-pose[2, 3])*rays[:, axis]/rays[:, 2]
            middle = np.median(coord)
            if np.mean(abs(coord-middle) < .024) < .69:
                raise ValueError("unresolved table boundary")
            return middle

        # The arm can hide a corner. Use multiple scan lines away from the links.
        v = np.arange(296, 338)
        if side:
            near = 166 + bright[v, 166:305].argmax(1) - .5
            outer = 609 - bright[v, 450:610][:, ::-1].argmax(1) + .5
            u = np.arange(305, 526)
        else:
            near = 474 - bright[v, 347:475][:, ::-1].argmax(1) + .5
            outer = bright[v, :110].argmax(1) - .5
            u = np.arange(102, 315)
        far = 176 + bright[176:290, u].argmax(0) - .5
        edges.append([edge(near, v, 0), edge(u, far, 0), edge(outer, v, 1)])
    (x0, x1, y1), (a, b, y0) = edges
    center = np.array([.25*(x0+x1+a+b), .5*(y0+y1)])
    if not (.10 < min(x0, a) <= max(x0, a) < .20 and abs(x0-a) < .04
            and .665 < min(x1, b) <= max(x1, b) < .86 and abs(x1-b) < .11
            and .52 < y1 < .68 and -.65 < y0 < -.45 and abs(center[1]) < .09):
        raise ValueError("inconsistent table edges")
    return center


def red(rgb):
    r, g, b = cv2.split(rgb.astype(np.int16))
    return (r > 20) & (r > g+15) & (r > b+9) & (g < .62*r) & (b < .72*r)


def vessel(rgb):
    mask = red(rgb)
    mask[:, :85] = mask[:, 536:] = False
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype('uint8'))
    ids = np.flatnonzero(stats[1:, 4] > 45) + 1
    if len(ids) != 1:
        raise ValueError("ambiguous red objects")
    x, y, w, h, area = stats[ids[0]]
    if not (x > 92 and x+w < 530 and 162 < y and y+h < 345
            and 17 < w < 88 and 18 < h < 90 and .57 < w/h < 1.65 and area > .49*w*h):
        raise ValueError("invalid vessel profile")
    # Use the longest solid run on each row to exclude the open handle.
    rows = []
    for j in range(y+int(.38*h), y+int(.74*h)):
        v = np.flatnonzero(labels[j] == ids[0])
        arc = max(np.split(v, np.flatnonzero(np.diff(v) > 1)+1), key=len)
        if len(arc) > .52*w:
            rows.append([.5*(arc[0]+arc[-1]), len(arc)])
    if len(rows) < .18*h:
        raise ValueError("broken sidewall")
    u, width = np.median(rows, axis=0)
    # Detect a bright aperture enclosed by a dark loop beside the body.
    roi = rgb[y-7:y+h+7, x-12:x+w+12]
    dark = (cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY) < 121).astype('uint8')
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((3, 3), 'uint8'))
    _, _, holes, xy = cv2.connectedComponentsWithStats(1-dark)
    handles = [np.sign(cx+x-12-u) for (i,j,dx,dy,size),(cx,cy) in zip(holes[1:],xy[1:])
               if 0 < i < i+dx < dark.shape[1] and 0 < j < j+dy < dark.shape[0]
                 and .49*width < abs(cx+x-12-u) < .97*width
                 and .18*h < cy-7 < .81*h and .13*h < dy < .75*h
                 and size >= max(6, .009*width*h)]
    if len(handles) > 1:
        raise ValueError("ambiguous loops")
    handle = int(handles[0]) if handles else 0
    return np.array([u, y+.5*(h-1)]), width, y-.5, y+h-.5, handle


def axis_xy(views, parts, lip, radius):
    """Use opposed mid-wall tangents. Ignore the loop, lip and foot."""
    normals, offsets = [], []
    for (im, cam), (uv, width, top, base, _) in zip(views, parts):
        gray = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY).astype(float)
        rows = []
        for j in range(int(top+.41*(base-top)), int(top+.82*(base-top))):
            pair = []
            for side in (-1, 1):
                xs = round(uv[0]+side*.5*width)+side*np.arange(-4, 5)
                slope = np.diff(gray[j, xs])
                k = np.argmax(slope)
                if slope[k] < 32 or k == 0 or k > 6:
                    break
                weights = np.maximum(0, slope[k-1:k+2])
                pair.append(np.average(xs[k-1:k+2]+.5*side, weights=weights))
            if len(pair) == 2 and abs(pair[1]-pair[0]-width) < .12*width:
                rows.append([np.mean(pair), j])
        if len(rows) < .16*(base-top):
            raise ValueError("uncertain side tangents")
        u, v = np.median(rows, axis=0)
        h, w = im.shape[:2]
        mat = cam['camera_to_world']
        f = h/(2*np.tan(np.deg2rad(cam['vertical_fov_deg'])*.5))
        n = mat[:3,1] - ((v-(h-1)/2)/f)*mat[:3,2]
        z = mat[2,3] - n[:2]@(lip[:2]-mat[:2,3])/n[2]
        axis = np.r_[lip[:2], z]
        arc = project(axis+radius*RING, im, cam)[:,0]
        u += project(axis[None], im, cam)[0,0] - .5*(arc.max()+arc.min())
        n = mat[:3,0] - ((u-(w-1)/2)/f)*mat[:3,2]
        normals.append(n[:2])
        offsets.append(n@mat[:3,3] - n[2]*z)
    xy = np.linalg.solve(normals, offsets)
    if norm(xy-lip[:2]) > .008:
        raise ValueError("inconsistent wall center")
    return xy


def locate(views):
    parts = [vessel(im) for im, _ in views]
    if [row[-1] for row in parts] != [-1, 0]:
        raise ValueError("no open handle")
    seed = triangulate(views, [p[0] for p in parts], .017)

    def errors(params):
        x, y, height, radius = params
        base = np.array([x, y, TABLE])
        wall = base + radius*RING
        result = []
        for (im, cam), (uv, width, top, bottom, _) in zip(views, parts):
            middle = project(wall + .47*height*UP, im, cam)[:, 0]
            lip = project(wall + height*UP, im, cam)
            foot = project(wall, im, cam)
            result.extend([.5*(middle.max()+middle.min()) - uv[0],
                           .5*(np.ptp(middle)-width),
                           lip[:, 1].min()-top, foot[:, 1].max()-bottom])
        return np.array(result)

    fit = least_squares(errors, np.r_[seed[:2], .085, .043], max_nfev=12)
    x, y, height, radius = fit.x
    # The higher magnification rig has a small parallax residual at the
    # far wall. Reject large disparities including mismatched mug starts.
    tolerance = 2.15 if _molmo_base(views[0][0], 0) == 1 else 3.2
    if (not fit.success or np.max(abs(fit.fun)) > tolerance or not .070 < height < .102
            or not .034 < radius < .052 or not .305 < x < .565 or not -.362 < y < -.125):
        raise ValueError("inconsistent supported mug")
    lip = np.array([x, y, TABLE+height])
    lip[:2] = axis_xy(views, parts, lip, radius)
    return lip, radius


def check_clear(views, goal):
    for rgb, cam in views:
        uv = project(np.r_[goal, TABLE][None], rgb, cam)[0]
        u,v = np.rint(uv).astype(int)
        area = rgb[v-14:v+15, u-18:u+19]
        if np.mean(area.min(2) > 147) < .96 or np.mean(np.ptp(area, axis=2)>28) > .01:
            raise ValueError("landing obstructed")
        # Reject a second prop or a tool in the mug. Limit the search to the
        # table interior and exclude the mug's own silhouette and shadow.
        region = np.zeros(rgb.shape[:2], 'uint8')
        corners = np.array([[.205,-.465,TABLE],[.68,-.465,TABLE],
                            [.68,.49,TABLE],[.205,.49,TABLE]])
        cv2.fillConvexPoly(region, np.rint(project(corners,rgb,cam)).astype('int32'), 1)
        p, width, top, bottom, _ = vessel(rgb)
        cx, cy = p
        yy, xx = np.indices(region.shape)
        extra = (rgb.max(2)<100) | (np.ptp(rgb, axis=2)>42)
        near = (abs(xx-cx)<width) & (yy>=top-2) & (yy<bottom+4)
        other = extra & (region>0) & ~near
        if cv2.connectedComponentsWithStats(other.astype('uint8'))[2][1:,4].max(initial=0)>22:
            raise ValueError("extra table object")
        cap = rgb[int(top)-10:int(top)-1, int(cx-width*.41):int(cx+width*.41)]
        median = np.median(cap)
        # A sloping rear table edge can cross the top of the strip. A
        # protruding tool also reaches the band immediately above the lip.
        dark = cap.max(2) < min(median-32,155)
        if (np.sum(dark)>5 and np.sum(dark[-4:])>3) or np.sum(np.ptp(cap, axis=2)>35)>5:
            raise ValueError("rim obstructed")


def wrist_check(op, cfg, lip, radius):
    image = op.wrist_image
    h, w = image.shape[:2]
    frame = op.site() @ cfg['wrist_mount']
    camera = dict(camera_to_world=frame, vertical_fov_deg=cfg['wrist_fov'])
    arc = project(lip+radius*RING, image, camera)
    mask = red(image)
    if np.count_nonzero((np.ptp(image, axis=2)>61) & ~mask)>80:
        raise ValueError("foreign wrist object")
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype('uint8'))
    large = stats[1:][stats[1:,4] > 120]
    if len(large) != 1 or np.mean(image[int(.75*h):].max(2)<80)<.47:
        raise ValueError("no matching wrist view")
    x, y, dx, dy, area = large[0]
    diameter = np.ptp(arc[:,0])
    # The two LAB rigs have different wrist magnification. Fit a scale about
    # the optical center using the left tangent, which is clear of the handle.
    wide = _molmo_base(ordered(op)[0][0], 0) == 0
    scale = 1. if wide else 1.27
    predicted = (arc-[.5*w,.5*h])*scale+[.5*w,.5*h]
    diameter *= scale
    inner = image[y:y+int(.55*dy), x+int(.26*dx):x+int(.60*dx)]
    if np.sum((inner.min(2)>18) & (inner.max(2)<128) & (np.ptp(inner,axis=2)<19))>32:
        raise ValueError("occupied interior")
    if not (abs(x-predicted[:,0].min()) < (.34*diameter if wide else .105*diameter) and abs(y+dy-predicted[:,1].max())<.68*diameter
            and .79*diameter < dx < 1.77*diameter and .36*diameter < dy < 1.68*diameter
            and area>.43*dx*dy and x>12 and x+dx<w-12 and y+dy<.55*h):
        raise ValueError("wrist and shoulders disagree")


    # Register the projected rim at its unobstructed left and lower tangents.
    # The free end of the handle is visible on the right in the wrist view.
    center = np.array([(w-1)/2, (h-1)/2])
    arc = center+scale*(arc-center)
    yy, xx = np.where(mask[y:y+dy,x:x+dx])
    yy, xx = yy+y, xx+x
    mid = x+.5*diameter
    floor = yy[np.abs(xx-mid)<.13*diameter]
    if len(floor) < 20:
        raise ValueError("missing rim tangent")
    offset = np.array([x-arc[:,0].min(), floor.max()-arc[:,1].max()])
    outside = xx > x+diameter+1
    if np.count_nonzero(outside) < 60 or abs(offset[1]) > .50*diameter:
        raise ValueError("no handle extension")
    f = h*scale/(2*np.tan(np.deg2rad(cfg['wrist_fov'])*.5))
    pixels = np.c_[xx[outside],yy[outside]] - center - offset
    rays = np.c_[pixels, np.full(len(pixels),f)] @ frame[:3,:3].T
    plane = TABLE+.6*(lip[2]-TABLE)
    xy = frame[:2,3] + rays[:,:2]*(plane-frame[2,3])/rays[:,2:] - lip[:2]
    reach = norm(xy, axis=1)/radius
    tip = np.argsort(reach)[-50:]
    angles = np.arctan2(xy[tip,1],xy[tip,0])
    axis = np.median(angles)
    if not (1.42 < np.median(reach[tip]) < 1.91 and np.std(angles) < .16
            and .30 < axis < 1.28):
        raise ValueError("uncertain handle direction")
    return axis


def fingers(op, commands):
    row = op.hold()
    for command in commands:
        op.grip = float(command)
        row[0, 7] = op.grip
        yield row.copy()


def engaged(op):
    if op.ik_fail_run or not op.grip+.049 < op.measured_grip < .86:
        raise ValueError(f"expansion contact lost {op.measured_grip:.4f}")


def side_offset(views, foot, radius):
    """Estimate lateral movement of the lower wall independently of finger closure."""
    planes, offsets = [], []
    for im, cam in views:
        arc = project(foot+radius*RING, im, cam)
        u = .5*(arc[:,0].min()+arc[:,0].max())
        width = np.ptp(arc[:,0])
        v = arc[:,1].max()
        mask = red(im)
        left, right = round(u-1.42*width), round(u+1.42*width)
        rows = np.flatnonzero(mask[:,left:right].sum(1) > .27*width)
        if len(rows) < .24*width or abs(rows[-1]-v) > .46*width:
            raise ValueError("unconfirmed foot")
        # Sample just above the lower arc. Do not follow the handle.
        measured = []
        last = rows[-1]
        for j in range(last-round(.32*width), last-round(.11*width)):
            xs = np.flatnonzero(mask[j,left:right])+left
            wall = max(np.split(xs, np.flatnonzero(np.diff(xs)>1)+1), key=len)
            if .71*width < len(wall) < 1.16*width:
                measured.append(.5*(wall[0]+wall[-1]))
        if len(measured) < 2:
            raise ValueError("lower wall hidden")
        h, w = im.shape[:2]
        mat = cam['camera_to_world']
        f = h/(2*np.tan(np.deg2rad(cam['vertical_fov_deg'])*.5))
        normal = mat[:3,0] - ((u-(w-1)/2)/f)*mat[:3,2]
        planes.append(normal[:2])
        offsets.append((np.median(measured)-u)*((foot-mat[:3,3])@mat[:3,2])/f)
    return np.linalg.solve(planes, offsets)


def bottom(op, radius, depth):
    """Check that the raised foot follows the hand in both views."""
    tool = op.site()[:3, 3]
    foot = tool - depth*UP
    estimates = []
    for im, cam in ordered(op):
        mask = red(im)
        ring = project(foot+radius*RING, im, cam)
        u = np.mean(ring[:,0])
        v = np.max(ring[:,1])
        width = np.ptp(ring[:,0])
        xs = slice(round(u-.45*width), round(u+.45*width))
        rows = np.flatnonzero(mask[:,xs].sum(1) > .27*width)
        if len(rows) < .24*width or abs(rows[-1]-v) > .46*width:
            raise ValueError("unconfirmed mug lift")
        m = np.asarray(cam['camera_to_world'])
        h = im.shape[0]
        slope = (rows[-1]+1-h/2) * (2*np.tan(np.deg2rad(cam['vertical_fov_deg'])*.5)/h)
        normal = m[:3,1] - slope*m[:3,2]
        estimates.append((normal@m[:3,3] - normal[:2]@foot[:2] - radius*norm(normal[:2]))/normal[2])
    if np.ptp(estimates) > .024 or min(estimates) < TABLE+.032:
        raise ValueError("inconsistent foot height")
    measured = tool[2] - np.mean(estimates)
    print("Mug depth", round(float(measured), 5), round(op.measured_grip, 4), flush=True)
    offset = side_offset(ordered(op), foot, radius)
    print("Mug offset", offset.round(5), flush=True)
    if norm(offset) > .022:
        raise ValueError("tilt or side slip")
    return np.clip(measured, depth-.003, depth+.019), offset


def transfer(op, cfg):
    views = ordered(op)
    goal = tabletop(views)
    lip, radius = locate(views)
    check_clear(views, goal)
    handle = wrist_check(op, cfg, lip, radius)
    if not .16 < norm(goal-lip[:2]) < .48 or op.site()[2,3] < lip[2]+.16:
        raise ValueError("invalid transfer")
    print("Mug fit", lip.round(5), round(radius, 5), "table center", goal.round(5), flush=True)
    # Seat opposite fingers across the same diagonal of the vessel, clear
    # of the handle roots. The axis stays fixed as the hand translates.
    yaw = handle+np.pi/4
    rotation = op.down_rotation([np.cos(yaw), np.sin(yaw)])
    print("Mug handle degrees", round(float(np.rad2deg(handle)), 3), flush=True)
    # Enter the hollow center closed. Expand against opposing inner walls.
    yield from move(op, lip+.105*UP, rotation, stride=.028)
    yield from fingers(op, [1.]*4)
    if op.measured_grip < .91:
        raise ValueError("entry not closed")
    pick = lip-.016*UP
    yield from move(op, pick, rotation, stride=.010, tol=.0014)
    if norm(op.site()[:2,3]-pick[:2]) > .0015:
        raise ValueError("entry off axis")
    # Approach contact slowly to avoid kicking the mug sideways, then load
    # both walls. Stop based on measured closure, including on smaller mugs.
    yield from fingers(op, [.90, .82, .76])
    for command in np.arange(.735, .365, -.022):
        yield from fingers(op, [command])
        if op.measured_grip > command+.040:
            break
    else:
        raise ValueError("no wall resistance")
    seated = float(op.measured_grip)
    yield from fingers(op, [seated-.072, seated-.100, seated-.128, seated-.155])
    engaged(op)
    origin = op.site()[:3,3]
    depth = origin[2]-TABLE
    lift = origin+.068*UP
    yield from move(op, origin+.012*UP, rotation, stride=.004, tol=.002)
    engaged(op)
    yield from move(op, lift, rotation, stride=.009, tol=.0025)
    engaged(op)
    bottom(op, radius, depth)
    for t in (.5, 1.):
        point = np.r_[lip[:2]+t*(goal-lip[:2]), lift[2]]
        yield from move(op, point, rotation, stride=.010, tol=.0025)
        engaged(op)
        reach, offset = bottom(op, radius, depth)
    # Compensate a small sideways drift. Release only over the support and
    # above the measured foot, with clearance for the final settling motion.
    landing = goal - offset*min(.80, .010/max(norm(offset), .001))
    yield from move(op, np.r_[landing, TABLE+reach+.009], rotation, stride=.007, tol=.0025)
    engaged(op)
    yield from fingers(op, np.linspace(op.measured_grip, 1., 5))
    yield from fingers(op, [1.]*3)
    if op.measured_grip < .90:
        raise ValueError("withdrawal blocked")
    yield from move(op, np.r_[landing, lip[2]+.117], rotation, stride=.015)
    yield from fingers(op, [0.]*4)
    print("Mug withdrawn", flush=True)
    hold = op.hold()
    while True:
        yield hold.copy()


def bind(router, *, enabled=False):
    """Explicit local opt-in. No mutations to shared routes or calibrations."""
    previous, k, policy = router.infer, router.keys, router.policy
    if not enabled:
        return previous

    def infer(owner, obs):
        session = getattr(owner, '_center_mug', None)
        text = obs.get(k.PROMPT, '')
        match = isinstance(text, str) and router.normalize(text) == PROMPT
        if session is None and not match:
            return previous(owner, obs)
        if getattr(owner, '_lab_fallback', False):
            return policy.original_infer(owner, obs)
        try:
            q = np.asarray(obs[k.JOINT_POSITION])
            g = np.asarray(obs[k.GRIPPER_POSITION])
            if (not match or q.shape not in ((7,), (1,7)) or q.dtype.kind not in 'iuf'
                    or not np.all((q >= policy.LOWER) & (q <= policy.UPPER))
                    or g.size != 1 or g.dtype.kind not in 'iuf' or not -.02 <= g.item() <= 1.02):
                raise ValueError("invalid packet")
            if session is None:
                if (owner._queries or g.item() > .055 or any(getattr(owner, name, None) is not None
                        for name in ('_standard','_native_route','_lab_operator','_drawer_session'))):
                    raise ValueError("late entry")
                cfg = policy.CALIBRATION['marker_beside']
                op = policy.ObservationOperator(cfg)
                op.base[2,3] = ARM_Z
                op.calibration = camera_pair(op.calibration)
                program = transfer(op, cfg)
            else:
                op, program = session
            op.update(obs)
            room = recorded_room(op.shoulder_images)
            if (not room or room[0] != 'molmo' or (session and room[1] != op.reverse_images)
                    or np.ptp(op.wrist_image)<25):
                raise ValueError("ambiguous cameras")
            op.reverse_images = room[1]
            row = next(program)
            if (row.shape != (1,8) or not np.isfinite(row).all() or op.ik_fail_run
                    or np.max(np.abs(row[0,:7]-op.q)) > .42
                    or np.any(row[0,:7] < policy.LOWER) or np.any(row[0,:7] > policy.UPPER)):
                raise ValueError("unreachable motion")
        except router.RECOVERABLE + (IndexError, StopIteration, OverflowError) as error:
            print("Mug defer", str(error), flush=True)
            owner._lab_fallback = True
            return policy.original_infer(owner, obs)
        owner._center_mug = (op, program)
        owner._queries += 1
        return {k.ACTION: row}

    return infer
