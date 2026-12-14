"""RC7 observation-only LAB overrides. No device or simulator imports."""
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

UP = np.array([0.,0.,1.])
norm = np.linalg.norm
PROMPTS = {'basket':'remove the cube from the basket', 'sponge':'remove the sponge from the drawer'}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def patch(op, settings, cube):
    """Project complete wrist contours onto the estimated upper surface."""
    rgb = op.wrist_image
    h,w = rgb.shape[:2]
    pose = op.site() @ np.asarray(settings['wrist_mount'])
    f = h / (2*np.tan(np.deg2rad(settings['wrist_fov'])/2))
    hue,sat,v = cv2.split(cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV))
    if cube:
        mask = ((hue<=10)|(hue>=170)) & (sat>=90) & (v>=28)
        level = settings.get('cube_level',.819)
    else:
        mask = (hue>=16)&(hue<=48)&(sat>=46)&(v>=33)
        level = .929
    contours = cv2.findContours(mask.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
    hits = []
    for c in contours:
        x,y,a,b = cv2.boundingRect(c)
        if min(x,y,w-x-a,h-y-b)<3 or cv2.contourArea(c)<340:
            continue
        uv = c[:,0,:] - [(w-1)/2,(h-1)/2]
        rays = np.c_[uv,np.full(len(uv),f)] @ pose[:3,:3].T
        if rays[:,2].max()>=-.16*f or pose[2,3]<=level:
            continue
        xyz = pose[:3,3] + rays*((level-pose[2,3])/rays[:,2:])
        xy = xyz[:,:2].astype('float32')
        box = cv2.minAreaRect(xy)
        pts = cv2.boxPoints(box)
        edges = np.diff(pts[:3],axis=0)
        short,long = sorted(box[1])
        if cv2.contourArea(xy)<.72*short*long:
            continue
        if cube:
            if not (.049<short<=long<.077 and short>.84*long):
                continue
        elif not (.058<short<.090 and .092<long<.132 and short<.88*long):
            continue
        axis = edges[np.argmax(norm(edges,axis=1))]
        axis = axis/norm(axis)
        hits.append((np.array(box[0]),np.r_[-axis[1],axis[0],0.],short,long))
    return hits[0] if len(hits)==1 else None


def move(op, target, rotation, stride=.022, tol=.004, limit=44):
    for _ in range(limit):
        pose = op.site()
        gap = target - pose[:3,3]
        if norm(gap)<tol and norm(rotation-pose[:3,:3])<.055:
            return
        if op.ik_fail_run>=4:
            break
        yield from op.step(pose[:3,3]+gap*min(1.,stride/max(norm(gap),1e-8)),rotation)
    raise ValueError('tracking residual %.4f m'%norm(gap))


def carry(op, xy, rot, floor, pad, lift_z, landing, span, release_z=None):
    pick = np.r_[xy,floor+pad]
    yield from move(op,np.r_[xy,lift_z],rot)
    yield from move(op,pick+.053*UP,rot,stride=.017)
    yield from move(op,pick,rot,stride=.009,tol=.0028)
    for i in range(1,8):
        op.grip = i/7.
        yield from op.step(pick,rot)
    yield from op.wait(4,rot)
    def retained():
        gap = .085*(1-op.measured_grip)
        require(.50*span < gap < min(.084,span+.020),'pinch lost or obstructed %.4f'%gap)
    retained()
    yield from move(op,np.r_[xy,lift_z],rot,stride=.013)
    retained()
    yield from move(op,np.r_[landing,lift_z],rot,stride=.018)
    retained()
    release = .750+pad+.009 if release_z is None else release_z
    yield from move(op,np.r_[landing,release],rot,stride=.014)
    retained()
    op.grip = 0.
    yield from op.wait(8,rot)
    yield from move(op,np.r_[landing,.750+pad+.132],rot)
    return {'phase':'released'}


def basket(op,settings):
    from basket_optics import cameras,check_entry,observe
    from lab_basket_geometry import fit_transfer_basket
    from lab_sprint_basket import axes,Stop
    check_entry(op)
    fit = {}
    try:
        rim,_ = fit_transfer_basket(op.last_obs,op.calibration,fit)
    except Stop as exc:
        raise ValueError(str(exc)) from exc
    plane = axes(rim[2])
    if fit['fitted_half_extents'][0]>fit['fitted_half_extents'][1]:
        plane = axes(rim[2]+np.pi/2)
    if plane[1,1]<0:
        plane = -plane
    half = np.sort(fit['fitted_floor_half_extents'])
    require(.94<fit['fitted_rim_z']<1.065 and min(half)>.09,'uncertain basket size')
    # A silhouette includes the projecting ends of the sloped walls.
    half = np.minimum(half,.78*np.sort(fit['fitted_half_extents']))
    yield from op.wait(12)
    profiles = cameras(settings)
    rot = op.down_rotation(plane[:,0])
    views = []
    # Keep the whole red face away from the top of the image. Move across
    # the short axis for a second estimate without hiding it behind a pad.
    for offset in ((0,.077),(-.052,.085),(.055,.078),(0,-.055),(-.052,-.05)):
        target = np.r_[rim[:2]+plane@offset,1.175]
        yield from move(op,target,rot,tol=.006)
        yield from op.wait(3,rot)
        seen = observe(op,profiles,patch,views)
        if seen is None:
            continue
        center,axis,short = seen
        local = (center-rim[:2])@plane
        clearance = half-np.abs(local)
        jaw = max((axis,np.cross(UP,axis)),key=lambda a:abs(a[:2]@plane[:,np.argmax(clearance)]))
        reserve = clearance-np.abs(jaw[:2]@plane)*.075-np.abs(np.cross(UP,jaw)[:2]@plane)*.014
        require(min(reserve)>.002,'insufficient basket clearance')
        rotation = op.down_rotation(jaw)
        # Tilt the wrist toward the interior, preserving vertical pad entry.
        tilt = np.clip(local[1]*.58,-.09,.09)
        rotation = Rotation.from_rotvec(tilt*np.r_[plane[:,0],0.]).as_matrix()@rotation
        print('Basket fit',rim.round(4),center.round(4),jaw.round(3),flush=True)
        # Exit across the long wall toward the near table corner.
        # The vertical forearm caught the far lip on a full descent.
        # Keep the wrist above that contact band through release.
        landing = rim[:2]+.38*plane[:,1]+.067*plane[:,0]
        # Engage the upper sidewalls, clear of the floor on either mount.
        return (yield from carry(op,center,rotation,.759,.041,fit['fitted_rim_z']+.105,
                                 landing,short,release_z=.886))
    raise ValueError('red square unresolved from two viewpoints')


def _sponge_setup(op, settings):
    """Check the target before even the first stationary command."""
    from lab_drawer_geometry import drawer_front

    prior = None
    for cmd in op.wait(12):
        pose = op.site()
        require(1.16 < pose[2,3] < 1.32 and pose[2,2] < -.93
                and -.02 <= op.measured_grip < .08, 'unexpected entry pose')
        front = drawer_front(op.shoulder_images, op.calibration, op.reverse_images, middle=True)
        require(front is not None, 'missing middle drawer')
        handle, out = front
        h,s,v = cv2.split(cv2.cvtColor(op.wrist_image, cv2.COLOR_RGB2HSV))
        mask = ((h>=16)&(h<=48)&(s>=46)&(v>=33)).astype('uint8')
        areas = cv2.connectedComponentsWithStats(mask)[2][1:,cv2.CC_STAT_AREA]
        require(np.count_nonzero(areas >= 600) == 1, 'ambiguous wrist color')
        hit = patch(op, settings, False)
        require(hit is not None, 'ambiguous sponge outline')
        xy, axis, width, length = hit
        delta = handle[:2] - xy
        require(out[1] > .86 and abs(axis@out) > .89
                and .105 < delta@out[:2] < .30
                and abs(delta@np.r_[out[1],-out[0]]) < .103,
                'inconsistent sponge and drawer')
        if prior is not None:
            require(norm(xy-prior) < .006, 'moving sponge')
        prior = xy
        yield cmd


def _rear_slide(op, rear, jaw, raked):
    """Limit commanded displacement as the raked fingers turn outward."""
    direction = jaw[:2]
    side = np.array([direction[1], -direction[0]])
    start = op.site()[2,3]
    require(.949 < start < .959, 'unexpected rear entry')
    # A raked, closed fingertip lies below the tool centre. Move out while
    # taking up the last few mm vertically, before a long push twists the edge.
    for _ in range(14):
        pose = op.site()
        xyz = pose[:3,3]
        require(not op.ik_fail_run and .855 <= op.measured_grip <= 1.02
                and op.grip == 1. and norm(raked-pose[:3,:3]) < .043
                and norm(xyz[:2]-rear) < .004, 'rear approach lost')
        if xyz[2] <= .9365:
            require(xyz[2] >= .931 and start-xyz[2] > .012, 'unexpected rear depth')
            break
        gap = np.r_[rear,.930] - xyz
        yield from op.step(xyz + gap * (.004/norm(gap)), raked)
    else:
        raise ValueError('rear edge outside reach')

    print('Sponge turn', xyz.round(5), round(op.measured_grip,4), flush=True)
    # Limit forward and downward lead relative to measured pose. The small
    # vertical preload goes away at the old sweep plane. Do not accumulate
    # position error against a jam, or infer success from the arm alone.
    history = []
    along = 0.
    for _ in range(44):
        pose = op.site()
        xy = pose[:2,3]
        z = pose[2,3]
        travel = (xy-rear)@direction
        require(not op.ik_fail_run and .855 <= op.measured_grip <= 1.02
                and norm(raked-pose[:3,:3]) < .047
                and .927 <= z <= .939 and abs((xy-rear)@side) < .004
                and -.004 < travel < .082, 'edge tracking lost')
        # Clear the last gap on the diagonal withdrawal. Require measured
        # travel as well as a completed reference before leaving the edge.
        if along >= .078 and travel >= .069:
            print('Sponge sweep', pose[:3,3].round(5), len(history), flush=True)
            return
        if len(history) >= 5:
            require(travel-history[-5] > .003, 'slide obstructed')
        history.append(travel)
        # A constant 3.8 mm lead lost most of its motion to servo lag.
        # Start gently, then advance the reference by 3 mm per observation.
        # Reduce the lead while still high or when the hand falls behind.
        advance = travel+.0038 if len(history) == 1 else along+.003
        along = min(.078, advance, travel+(.005 if z > .9335 else .0085))
        yield from op.step(np.r_[rear+along*direction,max(.930,z-.0026)], raked)
    raise ValueError('slide incomplete')


def sponge(op,settings):
    from lab_drawer_geometry import drawer_front
    front = drawer_front(op.shoulder_images,op.calibration,op.reverse_images,middle=True)
    require(front is not None,'missing open middle front')
    handle,out = front
    require(out[1]>.86,'ambiguous drawer direction')
    anchor = op.site().copy()
    def locate():
        hit = patch(op,settings,False)
        require(hit is not None,'missing complete yellow patch')
        xy,axis,short,long = hit
        if axis@out<0:
            axis = -axis
        depth = (handle[:2]-xy)@out[:2]
        across = (handle[:2]-xy)@np.r_[out[1],-out[0]]
        print('Wrist sponge',xy.round(4),axis.round(3),round(short,4),round(long,4),round(depth,4),flush=True)
        require(.052<depth<.30 and abs(across)<.103 and axis@out>.89,'patch outside drawer')
        return xy,axis,short
    xy,jaw,width = locate()
    yield from op.wait(2)
    again = locate()
    require(norm(again[0]-xy)<.005 and again[1]@jaw>.99,'unstable yellow patch')
    # Pressing the exposed top tipped the front edge into the drawer.
    # Enter the narrow rear gap with both fingers together and the wrist
    # tilted out over the opening. Push the short side at mid-height.
    side = np.cross(jaw,UP)
    flat = op.down_rotation(jaw)
    raked = Rotation.from_rotvec(-np.deg2rad(43)*side).as_matrix() @ flat
    rear = xy - (width/2+.004)*jaw[:2]
    op.grip = 1.
    yield from move(op,np.r_[xy+.062*jaw[:2],1.186],flat,stride=.015)
    pivot = op.site()[:3,3].copy()
    for alpha in np.linspace(0.,1.,9):
        yield from op.step(pivot,Rotation.from_rotvec(-np.deg2rad(43)*alpha*side).as_matrix()@flat)
    yield from move(op,np.r_[xy+.04*jaw[:2],1.047],raked,stride=.014)
    yield from move(op,np.r_[rear,.954],raked,stride=.009)
    yield from _rear_slide(op, rear, jaw, raked)
    yield from move(op,np.r_[rear+.078*jaw[:2],.971],raked,stride=.007)
    yield from move(op,np.r_[xy+.064*jaw[:2],1.184],raked,stride=.016)
    pivot = op.site()[:3,3].copy()
    for alpha in np.linspace(1.,0.,9):
        yield from op.step(pivot,Rotation.from_rotvec(-np.deg2rad(43)*alpha*side).as_matrix()@flat)
    op.grip = 0.
    yield from move(op,anchor[:3,3],anchor[:3,:3],stride=.015)
    yield from op.wait(4,anchor[:3,:3])
    pos,closing,span = locate()
    require(.038<(pos-xy)@jaw[:2]<.099 and abs((pos-xy)@side[:2])<.033,'slide not confirmed')
    rotation = op.down_rotation(closing)
    landing = np.r_[np.clip(handle[0],.37,.52),np.clip(handle[1]+.218,.298,.365)]
    return (yield from carry(op,pos,rotation,.9025,.015,1.124,landing,span))


def install(enabled):
    """Call once after the RC7 allowlist. Preserve all unrelated handlers."""
    import lab_repair
    import policy
    from lab_start_geometry import ARM_Z,camera_pair,recorded_room
    enabled = frozenset(enabled)
    require(enabled<=PROMPTS.keys() and enabled<=lab_repair.MOLMO_SKILLS,'unknown or disabled route')
    require(all(policy.ROUTES.get(PROMPTS[k])==k for k in enabled),'prompt collision')
    previous = lab_repair.repaired_program
    def program(op,skill,settings):
        if skill not in enabled:
            return (yield from previous(op,skill,settings))
        try:
            room = recorded_room(op.shoulder_images)
            require(room and room[0]=='molmo' and skill in lab_repair.MOLMO_SKILLS,'room or skill mismatch')
            op.reverse_images = room[1]
            op.base = op.base.copy()
            op.base[2,3] = ARM_Z
            op.calibration = camera_pair(op.calibration,room[0])
            if skill == 'sponge':
                yield from _sponge_setup(op, settings)
            return (yield from (basket if skill=='basket' else sponge)(op,settings))
        except (ValueError,ArithmeticError,cv2.error,np.linalg.LinAlgError) as e:
            op.request_flux = True
            return {'phase':str(e)}
    lab_repair.repaired_program = program
