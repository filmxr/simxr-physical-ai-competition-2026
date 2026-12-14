"""Optional RC7 adapter with the tested routes disabled by default."""
from . import controller
import numpy as np


def register(router):
    """Attach the candidate to a validation router only."""
    text = controller.PROMPT
    if text in router.ROUTES:
        raise ValueError("Already registered")

    class MosaicSession(router.StandardSession):
        def advance(self, observation):
            if router.normalize(self.spec["prompt"]) != text:
                return super().advance(observation)
            self.q = np.asarray(observation[router.keys.JOINT_POSITION], float).reshape(7)
            if not np.isfinite(self.q).all():
                raise ValueError("Invalid arm joints")
            grip = np.asarray(observation[router.keys.GRIPPER_POSITION], float).reshape(-1)
            if grip.size != 1 or not 0. <= grip[0] <= 1.:
                raise ValueError("Invalid gripper closure")
            self.measured_grip = float(grip[0])
            self.wrist_read = False
            pair = self.check_views(observation)
            if self.program is None:
                phases = controller.plan_prompt(self.spec["prompt"], dict(zip(controller.views, pair)),
                                                 router.panda_flange(self.q) @ router.PICK_TOOL)
                if self.steps == 0:
                    self.steps += 1
                    self.settle_command = self.q.astype(np.float32).astype(float)
                    return router.timing_pick.settle(self.q)
                self.program = controller.pick_steps(self, phases, router.PICK_TOOL, router.joint_row)
            self.wrist_image = observation.get(router.keys.WRIST)
            self.last = next(self.program)
            self.steps += 1
            return self.last

    router.StandardSession = MosaicSession
    router.ROUTES[text] = dict(kind="pick", prompt=text)


def enable_validated(router):
    from pathlib import Path
    import json
    if json.loads(Path(__file__).with_name("enabled.json").read_text()) == [controller.PROMPT]:
        register(router)
