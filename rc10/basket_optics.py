"""Camera geometry for the red die in a tapered basket. RGB and robot feedback only."""
import numpy as np
from scipy.spatial.transform import Rotation


def check_entry(op):
    """The measured open hand must be visible above the rim in both views."""
    from lab_skills import project
    from policy import LOWER, UPPER
    tip = op.site()[:3, 3]
    if (not np.all((LOWER <= op.q) & (op.q <= UPPER))
            or not -.015 <= op.measured_grip < .06 or not 1.12 < tip[2] < 1.35
            or np.mean(op.wrist_image[:150] > 225) < .02):
        raise ValueError('inconsistent open hand above basket')
    for name, camera in op.calibration.items():
        rgb = op.last_obs[name]
        x, y = np.rint(project(tip[None], rgb, camera)[0]).astype(int)
        if not (30 <= x <= rgb.shape[1]-30 and 28 <= y < 130
                and np.mean(rgb[y-28:y+5, x-30:x+30] < 50) > .20):
            raise ValueError('hand projection missing above rim')


def cameras(settings):
    # The second mount and vertical FOV come from a joint fit of stationary
    # pip projections in wrist RGB and measured flange trajectories.
    mount = np.asarray(settings['wrist_mount']).copy()
    mount[:3, 3] = [-.0503, .0198, -.1563]
    mount[:3, :3] = Rotation.from_rotvec([.01303, -.05874, -.01190]).as_matrix() @ mount[:3, :3]
    return settings, dict(settings, wrist_mount=mount, wrist_fov=50., cube_level=.8255)


def observe(op, profiles, patch, views):
    """Resolve the mount by parallax before committing to an approach."""
    origin = op.site()[:3, 3].copy()
    hits = [patch(op, profile, True) for profile in profiles]
    if any(hit is None for hit in hits):
        return None
    for start, old in views:
        if np.linalg.norm(start[:2] - origin[:2]) < .035:
            continue
        gaps = [np.linalg.norm(a[0] - b[0]) for a, b in zip(old, hits)]
        best = int(np.argmin(gaps))
        if gaps[best] > .0026 or max(gaps) - min(gaps) < .0015:
            continue
        xy, axis, short, long = hits[best]
        prior, direction, width, length = old[best]
        if max(abs(width-short), abs(length-long)) > .006:
            continue
        # The nearly square face can exchange its two axes between frames.
        cross = np.cross([0., 0., 1.], direction)
        aligned = max((direction, cross), key=lambda d: abs(d @ axis))
        if abs(aligned @ axis) < .995:
            continue
        jaw = axis + np.sign(aligned @ axis) * aligned
        print('Basket reprojection mm', np.round(np.array(gaps)*1000, 2), flush=True)
        return (prior+xy)/2, jaw/np.linalg.norm(jaw), (width+short)/2
    views.append((origin, hits))
    return None
