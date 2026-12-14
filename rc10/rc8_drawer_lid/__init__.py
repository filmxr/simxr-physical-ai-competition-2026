"""Install before the normal RC7 dispatch. No automatic registration."""
from types import SimpleNamespace
import cv2
import numpy as np
from .controller import decode, plan, order, localize, lid_steps, PROMPTS, DOWN


def thumbnail(pair):
    return np.stack([cv2.resize(decode(im),(64,36),interpolation=cv2.INTER_AREA)
                     for im in pair]).astype(np.int16)


class Session:
    def __init__(self, prompt, pair, timing, tool, joint_row):
        self.info, self.path = plan(prompt, pair)
        self.anchor = thumbnail(pair)
        self.prompt = prompt
        self.ctx = SimpleNamespace()
        self.make_program = timing.cube_steps
        self.ik = (tool, DOWN, joint_row)
        self.program = None
        self.sent = 0

    def advance(self, prompt, pair, joints):
        q = np.asarray(joints,dtype=float).reshape(7)
        small = thumbnail(pair)
        if small.shape!=self.anchor.shape:
            raise ValueError('Missing views')
        diff = np.minimum(abs(small[:,None]-self.anchor),40).mean(axis=(2,3,4))
        if (not np.isfinite(q).all() or self.prompt!=prompt or
                np.max(diff.diagonal())>17 or np.min(np.fliplr(diff).diagonal()-diff.diagonal())<6):
            raise ValueError('Camera, task or joint mismatch')
        # The first response holds home. Reconfirm both silhouettes before
        # motion, while the arm is still outside the lid search windows.
        if not self.sent and self.info['kind']=='lid':
            ordered, swapped = order(pair, lid=True)
            center, scores = localize(ordered, 'lid')
            if (swapped != self.info['swapped'] or np.max(diff.diagonal()) > 5 or
                    np.linalg.norm(center - self.info['lid']['xy']) > .006):
                raise ValueError('Changed lid setup')
            # Both independently accepted observations precede motion.
            # Fuse in calibrated table coordinates and rebuild the approach.
            first = self.info['lid']['xy']
            target = .5*(center + first)
            self.info['lid'].update(first_xy=first, second_xy=center.tolist(),
                                    second_confidence=scores, xy=target.tolist())
            self.path = lid_steps(target)
        if self.program is None:
            self.program = self.make_program(self.ctx, self.path, *self.ik)
        self.ctx.q = q
        batch = next(self.program)
        if not np.isfinite(batch).all() or batch.shape[1]!=8:
            raise ValueError('Invalid reply')
        self.sent += len(batch)
        return batch


def install(router, enabled=()):
    """Call install(sys.modules[__name__], enabled=(...)) before server.main()."""
    enabled = frozenset(enabled)
    if not enabled <= set(PROMPTS.values()):
        raise ValueError('Unknown lab motion')
    previous = router.infer
    keys = router.keys
    def infer(self, observation):
        if getattr(self,'_drawer_skip',False) or getattr(self,'_lab_fallback',False):
            return previous(self,observation)
        prompt = router.normalize(observation.get(keys.PROMPT,''))
        session = getattr(self,'_drawer_session',None)
        if session is None and PROMPTS.get(prompt) not in enabled:
            self._drawer_skip = True
            return previous(self,observation)
        try:
            pair = [observation[k] for k in router.CAMERAS]
            q = np.asarray(observation[keys.JOINT_POSITION],float).reshape(7)
            if session is None or (session.info['kind']=='lid' and not session.sent):
                # A session from a different robot setup cannot inherit this home approach.
                if not np.isfinite(q).all() or np.max(abs(q-[-.029,-.267,-.052,-1.645,-.054,1.579,.089]))>.08:
                    raise ValueError('Outside lab home configuration')
                if PROMPTS.get(prompt)=='lid':
                    grip = np.asarray(observation[keys.GRIPPER_POSITION],float).reshape(1)
                    if not np.isfinite(grip[0]) or abs(grip[0]) > .08:
                        raise ValueError('Expected open gripper')
            if session is None:
                session = Session(prompt,pair,router.timing_desk,router.CUBE_TOOL,router.joint_row)
                self._drawer_session = session
                batch = np.repeat(np.r_[q,0].astype(np.float32)[None,:],4,axis=0)
            else:
                batch = session.advance(prompt,pair,q)
            self._queries += 1
            return {keys.ACTION:batch}
        except (ValueError,TypeError,KeyError,ArithmeticError,cv2.error,np.linalg.LinAlgError):
            self._drawer_skip = True
            if session is not None:
                self._lab_fallback = True
            return previous(self,observation)
    router.infer = infer
