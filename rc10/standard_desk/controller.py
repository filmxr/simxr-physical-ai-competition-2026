"""One-shot RoboLab desk picks. The only observations are two RGB shoulder views."""
from pathlib import Path
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

HERE = Path(__file__).parent
ROUTES = {
    'Put the computer mouse on the keyboard': ('mouse', 'keyboard'),
    'Put the whiteboard marker in the mug': ('marker', 'mug'),
}
# Native RoboLab shoulder extrinsics and eef_frame home orientation.
AXES = Rotation.from_quat([[-.195, .399, .805, -.393], [.399, -.195, -.393, .805]])
ORIGINS = np.array([[.05, .57, .66], [.05, -.57, .66]])
ROTATION = np.array([[0., -1., 0.], [-1., 0., 0.], [0., 0., -1.]])
HOME = np.array([.3597, 0., .47177])
# Template search centers. The mug's right rim is occluded by the hand, so
# match the lower wall and refer that patch to the center of the opening.
WINDOWS = {
    'mouse': ((898, 381), (626, 564)),
    'keyboard': ((708, 388), (571, 388)),
    'marker': ((779, 523), (399, 442)),
    'mug': ((511, 466), (442, 320)),
}


def shoulders(images):
    try:
        pair = tuple(np.asarray(im) for im in images)
    except TypeError as exc:
        raise ValueError('Expected two shoulder images') from exc
    if len(pair) != 2 or any(im.shape != (720, 1280, 3) or im.dtype != np.uint8 for im in pair):
        raise ValueError('Expected two RGB uint8 shoulder views at 1280x720')
    a, b = [v[600:700, 1100:1200].mean() - v[600:700, 150:300].mean() for v in pair]
    if a > 20 and b < -20:
        return pair, False
    if b > 20 and a < -20:
        return pair[::-1], True
    raise ValueError('Ambiguous shoulder pair')


def project(point):
    rays = AXES.inv().apply(point - ORIGINS)
    return rays[:, :2] * [-500, 500] / rays[:, 2:] + [639.5, 359.5]


def locate(pair, name):
    pixels, scores = [], []
    for i, (u, v) in enumerate(WINDOWS[name]):
        tpl = cv2.imread(str(HERE / f'{name}{i}.png'))
        if tpl is None:
            raise ValueError(f'Missing {name} reference')
        h, w = tpl.shape[:2]
        x, y = u - w//2 - 60, v - h//2 - 60
        region = cv2.cvtColor(pair[i][y:y+h+120, x:x+w+120], cv2.COLOR_RGB2BGR)
        corr = cv2.matchTemplate(region, tpl, cv2.TM_CCOEFF_NORMED)
        _, score, _, (a, b) = cv2.minMaxLoc(corr)
        # A single keyboard spans over 210 px. Adjacent rows of keys give
        # local maxima inside its broad peak. Test for separate candidates
        # outside 24 px there, retaining 12 px on the smaller patches.
        radius = 24 if name == 'keyboard' else 12
        cv2.circle(corr, (a, b), radius, -1, -1)
        if score < .55 or score - corr.max() < .045:
            raise ValueError(f'Ambiguous {name} view {i} ({score:.3f}/{corr.max():.3f})')
        point = np.array([u+a-60, v+b-60])
        if name == 'mug' and i == 1:
            point += [-3, -24]
        pixels.append(point)
        scores.append(round(score, 4))
    fit = least_squares(lambda p: (project(p) - pixels).ravel(), [.45, 0, .03])
    z = .08 if name == 'mug' else .015
    if np.linalg.norm(fit.fun) > 5 or abs(fit.x[2]-z) > .022:
        raise ValueError(f'Inconsistent {name} stereo match')
    return fit.x[:2], scores


def marker_pose(pair):
    """Fit one desk yaw to both cap patches, allowing rotation during reset."""
    # Project the same horizontal axis into each camera. The two patches
    # rotate by different image angles for a given yaw on the desk.
    angles = np.arange(-50, 51, 5)
    origin = np.array([.27, .13, .017])
    directions = np.array([project(origin + .025*np.array([-np.sin(t), np.cos(t), 0.]))
                           for t in np.deg2rad(angles)]) - project(origin)
    projected = np.rad2deg(np.arctan2(directions[:, :, 1], directions[:, :, 0]))
    rotations = projected[len(angles)//2] - projected
    peaks = []
    for i, (u, v) in enumerate(WINDOWS['marker']):
        tpl = cv2.imread(str(HERE / f'marker{i}.png'))
        if tpl is None:
            raise ValueError('Missing marker reference')
        h, w = tpl.shape[:2]
        x, y = u - w//2 - 60, v - h//2 - 60
        region = cv2.cvtColor(pair[i][y:y+h+120, x:x+w+120], cv2.COLOR_RGB2BGR)
        view = []
        for deg in rotations[:, i]:
            matrix = cv2.getRotationMatrix2D((w//2, h//2), deg, 1.)
            patch = cv2.warpAffine(tpl, matrix, (w, h), borderMode=cv2.BORDER_REPLICATE)
            corr = cv2.matchTemplate(region, patch, cv2.TM_CCOEFF_NORMED)
            _, score, _, (a, b) = cv2.minMaxLoc(corr)
            cv2.circle(corr, (a, b), 12, -1, -1)
            view.append((score, score - corr.max(), [u+a-60, v+b-60]))
        peaks.append(view)
    best = max(range(len(angles)), key=lambda j: sum(view[j][0] for view in peaks))
    matches = [view[best] for view in peaks]
    if any(score < .55 or margin < .045 for score, margin, _ in matches):
        raise ValueError('Ambiguous marker cap')
    pixels = [point for _, _, point in matches]
    fit = least_squares(lambda p: (project(p) - pixels).ravel(), origin)
    if np.linalg.norm(fit.fun) > 5 or abs(fit.x[2]-.015) > .022:
        raise ValueError('Inconsistent marker stereo match')
    return fit.x[:2], [round(s, 4) for s, _, _ in matches], int(angles[best])


def plan(prompt, images):
    if not isinstance(prompt, str) or prompt not in ROUTES:
        raise ValueError('Unsupported desk instruction')
    pair, swapped = shoulders(images)
    source, target = ROUTES[prompt]
    yaw = 0
    if source == 'marker':
        pick, a, yaw = marker_pose(pair)
    else:
        pick, a = locate(pair, source)
    goal, b = locate(pair, target)
    info = dict(pick=pick.tolist(), goal=goal.tolist(), scores=[a, b], swapped=swapped)
    if source == 'marker':
        info['yaw_deg'] = yaw
    return info, trajectory(source, pick, goal, yaw)


def trajectory(source, pick, goal, marker_yaw=0):
    # Close across the short axis. Undo marker yaw during transfer so the
    # free end still points down the same line into the mug.
    mouse = source == 'mouse'
    turn = -90 if mouse else 90 + marker_yaw
    grasp = .159 if mouse else .154
    points = [
        ('align', pick, .37, turn, 0, 0, 36),
        ('descend', pick, grasp, turn, 0, 0, 31),
        ('close', pick, grasp, turn, 0, 1, 13),
        ('lift', pick, .38, turn, 0, 1, 32),
    ]
    if mouse:
        points += [
            ('transfer', goal, .38, turn, 0, 1, 44),
            ('lower', goal, .201, turn, 0, 1, 27),
            ('release', goal, .201, turn, 0, 0, 10),
            ('retreat', goal, .38, turn, 0, 0, 25),
        ]
    else:
        # Tilt about the pinch, directing the free end into the opening.
        turn = 90
        angle = 60
        wrist = goal + [0, .025 - .137*np.sin(np.deg2rad(angle))]
        points += [
            ('transfer', wrist, .31, turn, angle, 1, 54),
            ('lower', wrist, .198, turn, angle, 1, 27),
            ('release', wrist, .198, turn, angle, 0, 10),
            ('retreat', wrist, .36, turn, angle, 0, 25),
        ]
    last = np.r_[HOME, 0., 0.]
    for phase, xy, z, yaw, pitch, grip, ticks in points:
        end = np.r_[xy, z, yaw, pitch]
        for t in np.arange(1, ticks+1)/ticks:
            cmd = last + (end-last)*t*t*(3-2*t)
            rot = Rotation.from_euler('zx', cmd[3:], degrees=True).as_matrix() @ ROTATION
            yield phase, cmd[:3], rot, grip
        last = end
    for _ in range((900 if mouse else 600) - sum(p[-1] for p in points)):
        yield 'settle', end[:3], rot, 0
