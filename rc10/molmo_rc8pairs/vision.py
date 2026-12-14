"""Small-component stereo geometry for the two calibrated LAB shoulders."""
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


def _bowl_shapes(mask, receiver):
    matches = []
    for p in components(mask,23,4000):
        width,height = np.ptp(p,axis=0)+1
        if len(p)<.50*width*height:
            continue
        if receiver:
            valid = width>=30 and len(p)>=335 and 1.15<width/height<2.45
        else:
            valid = max(width,height)<=28 and .48<width/height<1.90
        if valid:
            matches.append(p)
    return matches


def _split_red(red, saturation, value):
    """Separate an apparent block/bowl bridge only with two distinct cores."""
    _,labels = cv2.connectedComponents(red.astype(np.uint8))
    core = (red & (saturation>128) & (value>23)).astype(np.uint8)
    core = cv2.morphologyEx(core,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    block = unique(_bowl_shapes(core,False),"red block core")
    bowl = unique(_bowl_shapes(core,True),"red bowl core")
    def parent(p):
        x,y = p[0].astype(int)
        return labels[y,x]
    if (parent(block) != parent(bowl) or len(block)<55
            or any(parent(p)!=parent(bowl) for p in _bowl_shapes(red,True))
            or len(block)+len(bowl)<.6*np.count_nonzero(labels==parent(block))):
        raise ValueError("unconfirmed red bridge")
    return block,bowl


def bowl_layout(views):
    groups = []
    splits = 0
    for im,_ in views:
        h,s,v = cv2.split(cv2.cvtColor(im,cv2.COLOR_RGB2HSV))
        bright = (s>66)&(v>15)
        red = bright & ((h>156)|(h<9))
        masks = [red, bright&(h>109)&(h<154), bright&(h>=62)&(h<98), red]
        points = []
        receiver = None
        for i, mask in enumerate(masks):
            # A close block can cover more pixels than the distant bowl's
            # lower area bound. Separate by span and filled silhouette.
            candidates = [receiver] if i==3 and receiver is not None else _bowl_shapes(mask,i==3)
            if i==0 and not candidates:
                # The near red block can touch the bowl in the JPEG mask.
                # Require the ordinary silhouettes in the other shoulder.
                block,receiver = _split_red(red,s,v)
                splits += 1
                candidates = [block]
            if not 1<=len(candidates)<=8:
                raise ValueError(f"bowl group {i} components {len(candidates)}")
            points.append([p.mean(0) for p in candidates])
        groups.append(points)
    # Reflections on an arm can create extra red silhouettes in one image.
    # Reject anything inconsistent with the other view and with support
    # on the tabletop. Never choose between two plausible stereo pairs.
    layout=[]
    for i,(left,right) in enumerate(zip(*groups)):
        candidates=[]
        for a in left:
            for b in right:
                try:
                    point=triangulate(views,(a,b),.014)
                except ValueError:
                    continue
                low,high=(.015,.07) if i==3 else (-.003,.036)
                if low<point[2]-TABLE<high:
                    candidates.append(point)
        layout.append(unique(candidates,f"stereo group {i}"))
    *blocks,bowl=layout
    if splits and (splits!=1 or np.ptp([p[2] for p in blocks])>.007
                   or not .009<bowl[2]-blocks[0][2]<.029):
        raise ValueError("inconsistent separated silhouettes")
    if not .015 < bowl[2]-TABLE < .07 or any(
            not -.003 < p[2]-TABLE < .036 or norm(p[:2]-bowl[:2])<.106 for p in blocks):
        raise ValueError("bowl layout inconsistent")
    if min(norm(x-y) for i,x in enumerate(blocks) for y in blocks[:i]) < .087:
        raise ValueError("overlapping sources")
    return blocks,bowl


def project(view, points):
    im,camera = view
    m = np.asarray(camera["camera_to_world"])
    xyz = (points-m[:3,3]) @ m[:3,:3]
    height,width = im.shape[:2]
    focal = .5*height/np.tan(np.deg2rad(camera["vertical_fov_deg"])/2)
    return focal*xyz[...,:2]/xyz[...,2:3]+[(width-1)/2,(height-1)/2]


def cube(views, drawer=False):
    # Fit the top face in both images. A centroid of all colored pixels
    # would follow the visible side of the cube as the shoulder changes.
    faces = []
    for im,_ in views:
        h,s,v = cv2.split(cv2.cvtColor(im,cv2.COLOR_RGB2HSV))
        mask = ((h<14)|(h>165))&(s>70)&(v>33)
        if drawer:
            # The front edge of the open drawer sometimes covers most of
            # the far top face. Require a bright red core in both views.
            choices=[]
            for p in components(mask,12,800):
                w,hgt=np.ptp(p,axis=0)
                red=v[tuple(p.astype(int).T[::-1])]
                if 5<=w<=47 and 2<=hgt<=25 and np.count_nonzero(red>85)>=6:
                    choices.append(p)
            face=unique(choices,"drawer cube top")
        else:
            face = unique([p for p in components(mask,24,800)
                           if np.ptp(p[:,0])>=8 and np.ptp(p[:,1])<=25],"red top")
        faces.append(face)
    top = triangulate(views,[p.mean(0) for p in faces])
    if not .040 < top[2]-TABLE < .081:
        raise ValueError("cube elevation")
    partial = drawer and np.ptp(faces[1][:,0])<11
    if partial:
        # A cropped far face biases its centroid. Use the complete near
        # outline at the calibrated cube height, retaining a stereo veto.
        if len(faces[0])<100 or np.ptp(faces[0][:,0])<18:
            raise ValueError("two partial cube faces")
        start,direction=ray(views[0],faces[0].mean(0))
        full=start+direction*((TABLE+.056-start[2])/direction[2])
        if (norm(full-top)>.024 or
                norm(project(views[1],full)-faces[1].mean(0))>7.5):
            raise ValueError("occluded cube reprojection")
        top=full
    # Search the square's rotation modulo 90 degrees using outline support.
    angles = np.arange(90)*np.pi/180.
    u = np.c_[np.cos(angles),np.sin(angles),np.zeros_like(angles)]
    v = np.cross(UP,u)
    corners = np.array([a*u+b*v for a in [-1,1] for b in [-1,1]]).transpose(1,0,2)
    directions = u[::6,:2].T
    errors = 0.
    for i,(view,obs) in enumerate(zip(views,faces)):
        if i and partial:
            continue
        uv = project(view,top+.028*corners)
        span = np.ptp(uv@directions,axis=1)
        errors += np.mean(abs(span-(np.ptp(obs@directions,axis=0)+1)),axis=1)
    k = int(np.argmin(errors))
    if errors[k]>(4.5 if partial else 9.):
        raise ValueError("cube face size")
    return top, u[k] if k>=45 else v[k]


def strip(views, dark=False, raised=False):
    """Match the two endpoints of a colored tabletop strip in both shoulders."""
    centers, ends = [], []
    for im,_ in views:
        h,s,v = cv2.split(cv2.cvtColor(im,cv2.COLOR_RGB2HSV))
        mask = ((h<14)|(h>165))&(s>70)&(v>33)
        pixels = []
        if dark:
            mask = (v<87)|((h>100)&(h<138)&(s>75)&(v<165))
        for p in components(mask,18,900):
            span = np.ptp(p,axis=0)
            if not (9<=span.max()<=76 and span.min()<=36):
                continue
            if dark:
                hue = h[p[:,1].astype(int),p[:,0].astype(int)]
                if np.sum((hue>99)&(hue<140)) < 10:
                    continue
            else:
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
