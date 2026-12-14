"""Camera geometry in the calibrated arm frame used by lab_repair."""
import numpy as np

TABLE = .750
UP = np.array([0., 0., 1.])
norm = np.linalg.norm


def ordered(op):
    from lab_start_geometry import recorded_room
    match = recorded_room(op.shoulder_images)
    if not match or match[0] != 'molmo':
        raise ValueError('unrecognized shoulder pair')
    pair = op.shoulder_images[::-1] if match[1] else op.shoulder_images
    return list(zip(pair, op.calibration.values(), strict=True))


def ray(view, pixel):
    rgb, camera = view
    m = np.asarray(camera['camera_to_world'])
    h, w = rgb.shape[:2]
    focal = h/(2*np.tan(np.deg2rad(camera['vertical_fov_deg'])/2))
    return m[:3, 3], m[:3, :3] @ np.r_[pixel - np.array([w-1, h-1])/2, focal]


def stereo(views, pixels, tolerance=.020):
    (a, u), (b, v) = [ray(view, p) for view, p in zip(views, pixels, strict=True)]
    s, t = np.linalg.lstsq(np.c_[u, -v], b-a, rcond=None)[0]
    p, q = a+s*u, b+t*v
    center = (p+q)/2
    if (min(s, t) <= 0 or norm(p-q) > tolerance or
            not (.22 < center[0] < .81 and abs(center[1]) < .51)):
        raise ValueError('inconsistent shoulder rays')
    return center


def move(op, target, rotation, stride=.020, tol=.003, limit=72):
    for _ in range(limit):
        pose = op.site()
        delta = target - pose[:3, 3]
        gap = norm(delta)
        if gap < tol and norm(pose[:3, :3]-rotation) < .045:
            return
        if op.ik_fail_run >= 4:
            break
        yield from op.step(pose[:3, 3]+delta*min(1., stride/max(gap, 1.e-7)), rotation)
    raise ValueError(f'pose residual {gap:.4f} m')
