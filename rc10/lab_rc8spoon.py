"""Molmo lab spoon transfer. Uses the RC7 camera and joint interfaces only."""
import cv2
import numpy as np

TABLE = .750
UP = np.array([0., 0., 1.])
norm = np.linalg.norm


def ordered(op):
    from lab_start_geometry import recorded_room
    match = recorded_room(op.shoulder_images)
    if not match or match[0] != "molmo":
        raise ValueError("unrecognized room")
    pair = op.shoulder_images[::-1] if match[1] else op.shoulder_images
    return list(zip(pair, op.calibration.values(), strict=True))


def ray(view, point):
    rgb, camera = view
    h, w = rgb.shape[:2]
    f = h / (2*np.tan(np.deg2rad(camera["vertical_fov_deg"])/2))
    m = np.asarray(camera["camera_to_world"])
    return m[:3, 3], m[:3, :3] @ np.r_[point - [(w-1)/2, (h-1)/2], f]


def triangulate(views, pixels, tolerance=.018):
    (a,u),(b,v) = [ray(view, point) for view,point in zip(views,pixels,strict=True)]
    t,s = np.linalg.lstsq(np.c_[u,-v], b-a, rcond=None)[0]
    p,q = a+t*u,b+s*v
    center = (p+q)/2
    if (min(t,s)<=0 or norm(p-q)>tolerance or
            not (.22<center[0]<.81 and abs(center[1])<.49)):
        raise ValueError("inconsistent shoulder rays")
    return center


def components(mask, low, high):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    for j in range(1,n):
        x,y,w,h,area = stats[j]
        if low <= area <= high and x > 90 and x+w < 535 and y > 115 and y+h < 349:
            row,col = np.where(labels==j)
            yield np.c_[col,row].astype(float)


def unique(candidates, name):
    if len(candidates)!=1:
        raise ValueError(f"{name} components {len(candidates)}")
    return candidates[0]


def strip(views, raised=False):
    """Match the two endpoints of a colored tabletop strip in both shoulders."""
    centers, ends = [], []
    for im,_ in views:
        h,s,v = cv2.split(cv2.cvtColor(im,cv2.COLOR_RGB2HSV))
        mask = ((h<14)|(h>165))&(s>70)&(v>33)
        pixels = []
        for p in components(mask,18,900):
            span = np.ptp(p,axis=0)
            if not (9<=span.max()<=76 and span.min()<=36):
                continue
            # The native arm produces dark red JPEG flecks at its
            # silhouette. A red strip has a lit core, even in shadow.
            value=v[tuple(p.astype(int).T[::-1])]
            if np.count_nonzero(value>82)<max(6,.12*len(p)):
                continue
            singular=np.linalg.svd(p-p.mean(0),compute_uv=False)
            if not raised and singular[0]<2.5*singular[1]:
                continue
            pixels.append(p)
        pts = unique(pixels,"prop")
        centers.append(pts.mean(0))
        _,_,basis = np.linalg.svd(pts-centers[-1],full_matrices=False)
        axis = basis[0]*np.sign(basis[0,0])
        along = pts@axis
        lo,hi = np.quantile(along,[.12,.88])
        ends.append([pts[along<=lo].mean(0),pts[along>=hi].mean(0)])
    center = triangulate(views,centers,.022)
    if raised:
        return center
    if not -.002 < center[2]-TABLE < .038:
        raise ValueError("prop not on table")
    candidates = []
    for sign in [1,-1]:
        try:
            a,b = [triangulate(views,pair,.021) for pair in zip(ends[0],ends[1][::sign])]
        except ValueError:
            continue
        if abs(a[2]-b[2])>.019 or not .043<norm(b-a)<.126:
            continue
        d = b-a
        d[2] = 0.
        candidates.append(d/norm(d))
    return center,unique(candidates,"prop axis")


def cup(views):
    centers = []
    for im,_ in views:
        h,s,v = cv2.split(cv2.cvtColor(im,cv2.COLOR_RGB2HSV))
        p = unique([p for p in components((h>88)&(h<130)&(s>75)&(v>23),190,3200)
                    if .55 < np.ptp(p[:,0])/max(np.ptp(p[:,1]),1.) < 1.65],"cup")
        centers.append(p.mean(0))
    point = triangulate(views,centers)
    if not .024<point[2]-TABLE<.069:
        raise ValueError("cup elevation")
    return point


def move(op, target, rotation, stride=.025, tol=.004, limit=64):
    for _ in range(limit):
        pose = op.site()
        delta = target - pose[:3,3]
        gap = norm(delta)
        if gap < tol and norm(pose[:3,:3]-rotation) < .055:
            return
        if op.ik_fail_run >= 4:
            break
        yield from op.step(pose[:3,3]+delta*min(1.,stride/max(gap,1.e-7)),rotation)
    raise ValueError(f"pose residual {gap:.4f} m")


def pinch(op, point, rotation):
    yield from move(op,point,rotation,stride=.013,tol=.0024)
    for i in range(1,8):
        op.grip = i/7.
        yield from op.step(point,rotation)
    yield from op.wait(4,rotation)


def held(op):
    if not .035 < op.measured_grip < .992:
        raise ValueError(f"grip unconfirmed {op.measured_grip:.4f}")


def let_go(op,rotation):
    op.grip = 0.
    yield from op.wait(8,rotation)


def low_pick(op,center,rotation):
    # Reuse the two observed support bands and calibrated grip-dependent pad depth.
    from lab_marker_geometry import _support_height
    yield from move(op,np.r_[center,TABLE+.134],rotation)
    depth = op.site()[2,3]-op.finger_bottom()
    floor = yield from _support_height(op,center,rotation,depth)
    if floor is None:
        raise ValueError("table support unresolved")
    for i in range(31):
        site = op.site()[:3,3]
        gap = op.finger_bottom()-floor
        if not -.003 < gap < .011 or norm(site[:2]-center)>.007:
            raise ValueError("pad clearance")
        op.grip = min(1.,(i+1)/16)
        yield from op.step(np.r_[center,site[2]+np.clip(.0016-gap,-.0017,.0017)],rotation)
    yield from op.wait(4,rotation)
    return floor


def turn(op,rotation,axis,angle):
    from scipy.spatial.transform import Rotation
    pivot = op.site()[:3,3]
    for step in np.linspace(0,angle,max(3,int(abs(angle)/.07)+1))[1:]:
        goal = Rotation.from_rotvec(axis*step).as_matrix()@rotation
        yield from op.step(pivot,goal)
        yield from op.wait(1,goal)
    yield from move(op,pivot,goal)
    held(op)
    return goal


def spoon_sequence(op,views):
    red,axis = strip(views)
    receiver = cup(views)
    if norm(red-receiver)<.20:
        raise ValueError("cup and spoon overlap")
    rotation = op.down_rotation(np.cross(UP,axis))
    print("Lab fit sequence",red.round(4),axis.round(4),receiver.round(4),flush=True)
    source = red[:2]-.018*axis[:2]
    floor = yield from low_pick(op,source,rotation)
    rim = np.r_[receiver[:2],floor+.080]
    grasp = op.site()
    reach = np.r_[source,floor+.005]+.115*axis
    local = grasp[:3,:3].T@(reach-grasp[:3,3])
    yield from move(op,grasp[:3,3]+.215*UP,rotation,stride=.013)
    held(op)
    rotation = yield from turn(op,rotation,np.cross(axis,-UP),np.deg2rad(80))
    point = rim+.003*axis-rotation@local
    yield from move(op,point+.058*UP,rotation,stride=.016)
    held(op)
    # Seat the spoon below the lip while it is still grasped. The terminal
    # command may leave several millimetres of tracking error.
    yield from move(op,point-.067*UP,rotation,stride=.008,tol=.0025)
    held(op)
    yield from let_go(op,rotation)
    yield from move(op,point+.130*UP,rotation)
    yield from op.wait(9,rotation)
    # Require a fresh, stationary stereo observation of the exposed end.
    first = strip(ordered(op),raised=True)
    yield from op.wait(6,rotation)
    red = strip(ordered(op),raised=True)
    if (norm(red-first)>.006 or norm(red[:2]-rim[:2])>.082
            or not .008<red[2]-rim[2]<.113):
        raise ValueError("exposed end unresolved")
    lean = red-rim
    direction = lean if norm(lean[:2])>.009 else axis
    down = op.down_rotation(np.cross(UP,direction))
    # Undo the pitch in free space before approaching the exposed end.
    # An abrupt orientation change previously drove the hand to table level.
    from scipy.spatial.transform import Rotation
    delta=Rotation.from_matrix(down@rotation.T).as_rotvec()
    pivot=op.site()[:3,3].copy()
    for alpha in np.linspace(0,1,int(np.ceil(norm(delta)/.09))+1)[1:]:
        yield from op.step(pivot,Rotation.from_rotvec(alpha*delta).as_matrix()@rotation)
        if norm(op.site()[:3,3]-pivot)>.025:
            raise ValueError("cup withdrawal drift")
    rotation=down
    pickup = np.r_[red[:2],max(rim[2]+.025,red[2]-.002)]
    yield from move(op,pickup+.118*UP,rotation)
    yield from pinch(op,pickup,rotation)
    held(op)
    # Use the actual grip height on the cup-supported spoon. The hand may
    # undershoot the stereo target during the last closing steps.
    datum = op.site()[2,3]
    yield from move(op,pickup+.120*UP,rotation,stride=.012)
    held(op)
    # Reference the landing to the cup, independent of which way the
    # exposed handle leaned. Leave room for it to rotate onto the table.
    inward = -rim[:2] / norm(rim[:2])
    goal = np.r_[rim[:2]+.200*inward,datum]
    yield from move(op,goal+.120*UP,rotation,stride=.017)
    yield from move(op,goal+.019*UP,rotation,stride=.009)
    # The cup floor supports the bowl a few mm above the bare surface.
    # Descend a further 2 mm past the reference with short final steps.
    yield from move(op,goal-.002*UP,rotation,stride=.0035,tol=.0015)
    held(op)
    # Open fully on the very next command so the tipping handle clears
    # both pads even when the next observation is delayed.
    op.grip = .60
    yield from op.wait(1,rotation)
    yield from let_go(op,rotation)
    if op.measured_grip > .045:
        raise ValueError("table release obstructed")
    yield from move(op,goal+.132*UP,rotation)
    return {"phase":"released"}


PROMPT = "put the spoon in the cup, then put the spoon on the table"
SKILL = "spoon_sequence"


def install():
    """Install once after standard_router sets the Molmo allowlist."""
    import policy
    import lab_repair
    if SKILL in lab_repair.MOLMO_SKILLS or policy.ROUTES.get(PROMPT, SKILL) != SKILL:
        raise ValueError("spoon route conflict")
    previous = lab_repair.previous_program

    def transfers(op, skill, settings):
        if skill != SKILL:
            return (yield from previous(op, skill, settings))
        try:
            return (yield from spoon_sequence(op, ordered(op)))
        except (ValueError, ArithmeticError, cv2.error, np.linalg.LinAlgError) as error:
            op.request_flux = True
            return {"phase":str(error)}

    policy.CALIBRATION.setdefault(SKILL, policy.CALIBRATION["marker_beside"])
    policy.ROUTES[PROMPT] = SKILL
    lab_repair.MOLMO_SKILLS = lab_repair.MOLMO_SKILLS.union({SKILL})
    lab_repair.previous_program = transfers
