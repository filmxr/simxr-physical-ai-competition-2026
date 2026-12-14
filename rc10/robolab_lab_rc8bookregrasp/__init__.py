"""Session interface for the offline LAB controllers."""
import numpy as np
import cv2
from .book import ROUTES, plan, raised, take, OUT
from .vision import rgb_pair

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
    """One instance per episode. Reject an uncertain start and latch failures."""
    def __init__(self):
        self.program=self.anchor=self.prompt=self.info=None
        self.failed=False
        self.empty_hold=None
        self.observed=None

    def _program(self,steps):
        import timing_desk
        steps=list(steps)
        self.phases=iter(chunk[0][0] for chunk in timing_desk._chunks(steps))
        self.program=timing_desk.cube_steps(self,steps,TOOL,None,joint_row)

    def advance(self,prompt,images,joints,*,wrist=None,grip=None):
        if self.failed:
            raise ValueError('Previously rejected')
        self.failed=True
        pair=rgb_pair(images)
        self.q=np.asarray(joints,float).reshape(7)
        if not np.isfinite(self.q).all():
            raise ValueError('Invalid measured arm joints')
        small=np.stack([cv2.resize(im,(64,36),interpolation=cv2.INTER_AREA) for im in pair]).astype(np.int16)
        if self.anchor is None:
            self.info,_=plan(prompt,pair,wrist=wrist)
            self.anchor,self.prompt=small,prompt
            result=np.tile(np.r_[self.q,0.].astype(np.float32),(4,1))
        else:
            if self.prompt!=prompt or np.minimum(np.abs(self.anchor-small),32).mean((1,2,3)).max()>=16:
                raise ValueError('Scene changed during motion')
            if self.program is None:
                info,path=plan(prompt,pair,wrist=wrist)
                if self.info['swapped']!=info['swapped'] or np.linalg.norm(np.subtract(info['center'],self.info['center']))>.003:
                    raise ValueError('Unstable start')
                self.info=info
                self._program(path)
            phase=next(self.phases,None)
            # The turn spans three replies. Localize once at the parked
            # pose and keep advancing the same motion on later requests.
            if self.empty_hold is None and phase=='reorient' and self.observed is None:
                center=np.array(self.info['center'])
                target=raised(pair[::-1] if self.info['swapped'] else pair,center)
                if target is None:
                    self.empty_hold=np.tile(np.r_[self.q,0.].astype(np.float32),(18,1))
                else:
                    self.observed=target.tolist()
                    self._program(take(target,center+(.175+.011-.188)*OUT))
                    assert next(self.phases)=='reorient'
            if self.empty_hold is None and phase=='transfer':
                closure=float(np.asarray(grip,dtype=float).reshape(()))
                if not np.isfinite(closure):
                    raise ValueError('Missing gripper feedback')
                if closure>.96:
                    self.empty_hold=np.tile(np.r_[self.q,0.].astype(np.float32),(18,1))
            result=next(self.program) if self.empty_hold is None else self.empty_hold.copy()
        self.failed=False
        return result
