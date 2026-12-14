"""Install alongside RC7's timing_desk and pose_ik modules."""
import numpy as np
import cv2
from .controller import plan, MARKER
from .vision import rgb_pair

HOME_Q = np.array([-.029,-.267,-.052,-1.645,-.054,1.579,.089])
TOOL = np.eye(4)
TOOL[2,3]=.155
LOWER = np.array([-2.8973,-1.7628,-2.8973,-3.0718,-2.8973,-.0175,-2.8973])
UPPER = np.array([2.8973,1.7628,2.8973,-.0698,2.8973,3.7525,2.8973])


def joint_row(q,tool,xyz,rotation,grip):
    try:
        from pose_ik import joint_targets
    except ImportError:
        from positronic.simulator.robolab.pose_ik import joint_targets
    pose=np.eye(4)
    pose[:3,3],pose[:3,:3]=xyz,rotation
    a=joint_targets(pose,q,tool,np.minimum(LOWER,q),np.maximum(UPPER,q))
    if not np.isfinite(a).all():
        raise ValueError('Nonfinite IK solution')
    return np.r_[a,grip].astype(np.float32)[None,:]


class Session:
    """One instance per episode. ValueError is a latched refusal."""
    def __init__(self):
        self.program = self.anchor = self.info = None
        self.failed = False

    def advance(self, prompt, images, joints):
        if self.failed:
            raise ValueError('Previously rejected')
        self.failed = True
        if prompt != MARKER:
            raise ValueError('Unexpected instruction')
        self.q = np.asarray(joints, float).reshape(7)
        if (not np.isfinite(self.q).all() or np.any(self.q < LOWER-.005)
                or np.any(self.q > UPPER+.005)
                or (self.program is None and np.max(np.abs(self.q-HOME_Q)) > .05)):
            raise ValueError('Unexpected measured arm posture')
        pair = rgb_pair(images)
        small = np.stack([cv2.resize(im,(64,36),interpolation=cv2.INTER_AREA)
                          for im in pair]).astype(np.int16)
        if self.anchor is None:
            self.info, _ = plan(prompt, pair)
            self.anchor = small
            result = np.tile(np.r_[self.q,0.].astype(np.float32), (4,1))
        else:
            if np.minimum(np.abs(self.anchor-small),32).mean((1,2,3)).max() >= 16:
                raise ValueError('Scene changed during motion')
            if self.program is None:
                import timing_desk
                info, path = plan(prompt, pair)
                if (self.info['swapped'] != info['swapped'] or
                        np.linalg.norm(np.subtract(info['center'],self.info['center'])) > .018):
                    raise ValueError('Unstable start')
                self.info = info
                self.program = timing_desk.cube_steps(self, path, TOOL, None, joint_row)
            result = next(self.program)
        self.failed = False
        return result
