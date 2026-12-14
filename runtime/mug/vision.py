"""Estimate tabletop mug pose from the two fixed RGB views (no simulator inputs)."""
from pathlib import Path
import cv2,numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
VIEWS=('over_shoulder_left_camera','over_shoulder_right_camera')
CROPS=((590,245,910,515),(330,235,650,505))
def features(images):
    parts=[]
    for im,(x,y,X,Y) in zip(images,CROPS):
        patch=im[y:Y,x:X]
        hsv=cv2.cvtColor(patch,cv2.COLOR_RGB2HSV)
        h,s,v=cv2.split(hsv)
        mask=(((h<=3)|(h>=173))&(s>=90)&(v>=38)).astype(np.float32)
        parts.append(cv2.resize(mask,(40,34),interpolation=cv2.INTER_AREA).ravel())
    return np.concatenate(parts)
class Vision:
    def __init__(self,path):
        data=np.load(path);self.x=data['x'];self.y=data['y'];self.tree=cKDTree(self.x)
    def describe(self, images):
        feature = features(images)
        return feature, float(self.tree.query(feature, k=1)[0])

    def pose(self, images):
        return self.estimate(features(images))

    def estimate(self, feature):
        dist, ids = self.tree.query(feature, k=12)
        x = self.x[ids] - feature
        mat = x @ x.T + np.eye(len(ids)) * (.03 + .03 * dist[0]**2)
        weights = np.linalg.solve(mat, np.ones(len(ids)))
        weights = np.clip(weights / weights.sum(), -.12, 1)
        weights /= weights.sum()
        poses = self.y[ids].copy()
        poses[:, 3:] *= np.where(poses[:, 3:] @ poses[0, 3:] < 0, -1., 1.)[:, None]
        pose = weights @ poses
        pose[3:] /= max(1e-8, np.linalg.norm(pose[3:]))
        return pose



# Fixed shoulder geometry of the local RoboLab DROID preset, in robot-root
# coordinates with OpenGL camera axes. Used only when mask-neighbor fit degrades.
SHOULDER_ORIGINS = (np.array([.05, .57, .66]), np.array([.05, -.57, .66]))
SHOULDER_AXES = tuple(
    Rotation.from_quat(q, scalar_first=True).as_matrix()
    for q in ((-.393, -.195, .399, .805), (.805, .399, -.195, -.393))
)


def red_rays(image, axes):
    hue, saturation, value = cv2.split(cv2.cvtColor(image, cv2.COLOR_RGB2HSV))
    mask = (((hue <= 3) | (hue >= 173)) & (saturation >= 90) & (value >= 38)).astype(np.uint8)
    count, _, sizes, centers = cv2.connectedComponentsWithStats(mask)
    height, width = image.shape[:2]
    focal = width * 2.1 / 5.376
    for i in range(1, count):
        area = sizes[i, cv2.CC_STAT_AREA]
        if not (150 <= area <= 16000):
            continue
        x, y = centers[i]
        ray = axes @ [((x - (width - 1) / 2) / focal), (-(y - (height - 1) / 2) / focal), -1.]
        yield ray / np.linalg.norm(ray)


def recover_position(images, prior):
    starts = list(SHOULDER_ORIGINS)
    left = list(red_rays(images[0], SHOULDER_AXES[0]))
    right = list(red_rays(images[1], SHOULDER_AXES[1]))
    solutions = []
    for u in left:
        for v in right:
            distances = np.linalg.lstsq(np.column_stack((u, -v)), starts[1] - starts[0], rcond=None)[0]
            if np.min(distances) <= 0.0:
                continue
            closest_left = starts[0] + distances[0] * u
            closest_right = starts[1] + distances[1] * v
            center = (closest_left + closest_right) / 2.
            gap = np.linalg.norm(closest_left - closest_right)
            change = np.linalg.norm(center - prior)
            if gap < .026 and change < .080 and .26 < center[0] < .67 and abs(center[1]) < .29:
                solutions.append((gap + .5 * change, center, gap))
    if not solutions:
        return None
    ranked = sorted(solutions, key=lambda match: match[0])
    _, center, gap = ranked[0]
    if len(ranked) > 1 and ranked[1][0] - ranked[0][0] < .007 and np.linalg.norm(ranked[1][1] - center) > .035:
        return None
    return center, gap

class OrderedViews:
    """Infer camera order on clear views before issuing a grasp action."""

    def __init__(self, vision):
        self.vision = vision
        self.reverse = None

    def observe(self, images, recovery=False):
        if self.reverse is None:
            forward = self.vision.describe(images)
            reverse = self.vision.describe(images[::-1])
            self.reverse = reverse[1] < forward[1]
            feature, distance = reverse if self.reverse else forward
            other_distance = forward[1] if self.reverse else reverse[1]
            if distance > 5.2 or other_distance - distance < .9:
                self.reverse = None
                return None, distance
        else:
            feature, distance = self.vision.describe(images[::-1] if self.reverse else images)
        pose = self.vision.estimate(feature)
        if recovery and distance > 5.8:
            vertical = 1. - 2. * (pose[4]**2 + pose[5]**2)
            if .56 < vertical < .97 and abs(pose[2] - .09) < .048:
                ordered = images[::-1] if self.reverse else images
                correction = recover_position(ordered, pose[:3])
                if correction is not None:
                    point, gap = correction
                    pose[:3] = point
                    distance = 4.7 + 29. * gap
        return pose, distance

def build():
    import json
    x=[];y=[];groups=[]
    for folder in sorted(Path('episodes').glob('s*/repeat')):
        if not (folder/'trace.json').is_file():continue
        rows=json.loads((folder/'trace.json').read_bytes())
        vids=[cv2.VideoCapture(str(folder/(v+'.mp4'))) for v in VIEWS]
        for i,row in enumerate(rows):
            if not all(v.grab() for v in vids):break
            if i%7:continue
            imgs=[cv2.cvtColor(v.retrieve()[1],cv2.COLOR_BGR2RGB) for v in vids]
            x.append(features(imgs));y.append(row['mug']);groups.append(folder.parent.name)
        for v in vids:v.release()
    np.savez_compressed('mugctrl/vision.npz',x=np.array(x),y=np.array(y),groups=groups)
if __name__=='__main__':build()
