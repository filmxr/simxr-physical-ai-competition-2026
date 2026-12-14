"""Gate the lab and red mug policies before any session can emit controller actions."""
import cv2
import numpy as np
from flux3_serving import keys, server
import mug_router
from lab_marker_geometry import carry_marker
from lab_drawer_geometry import close_drawer, drawer_front
import policy
from lab_start_geometry import ARM_Z, camera_pair, lift_shadows, recorded_room, translate_block, place_outer_cup

previous_program = policy.program
PreviousOperator = policy.ObservationOperator


class CameraOperator(PreviousOperator):
    use_dark_faces = False

    @property
    def last_obs(self):
        frames = super().last_obs
        if self.use_dark_faces:
            for name in self.calibration:
                frames[name] = lift_shadows(frames[name])
        return frames


def repaired_program(operator, skill, settings):
    match = recorded_room(operator.shoulder_images)
    if skill not in MOLMO_SKILLS or not match or match[0] != "molmo":
        operator.request_flux = True
        return {}
    scene = match[0]
    if skill not in {"drawer", "sponge"}:
        operator.use_dark_faces = skill != "basket"
        operator.base = np.array(operator.base)
        operator.base[2, 3] = ARM_Z
        settings = dict(settings, shoulders=camera_pair(operator.calibration, scene))
        operator.calibration = settings["shoulders"]
    if skill == "flip":
        # Only the original 45-degree controller has native evidence.
        operator.robolab_flip = False
    if skill == "unstack_boxes":
        from lab_box_geometry import unstack
        return (yield from unstack(operator,settings["shoulders"],match[1]))
    if skill in {"marker_bowl","marker_beside","marker"}:
        if skill=="marker":
            operator.pad_depth=np.asarray(policy.CALIBRATION["marker_beside"]["marker_pad_depth"])
        return (yield from carry_marker(operator, settings["shoulders"], match[1],skill))
    if skill == "sponge":
        from lab_sprint_sponge import sponge_out_of_drawer
        cameras=camera_pair(operator.calibration,scene)
        front=drawer_front(operator.shoulder_images,cameras,match[1],middle=True)
        if front:
            operator.base=operator.base.copy()
            operator.base[2,3]=ARM_Z
            wrist=(np.asarray(settings["wrist_mount"]), float(settings["wrist_fov"]))
            return (yield from sponge_out_of_drawer(operator,cameras,wrist,lambda:operator.shoulder_images,
                                                     drawers=[(0.,match[1],*front)]))
    if skill == "drawer":
        operator.base = np.array(operator.base)
        operator.base[2, 3] = ARM_Z
        return (yield from close_drawer(operator, camera_pair(operator.calibration, scene), match[1]))
    if skill == "nest_cups":
        return (yield from place_outer_cup(operator, settings["shoulders"], match[1]))
    if skill == "yellow":
        return (yield from translate_block(operator, settings["shoulders"], match[1]))
    return (yield from previous_program(operator, skill, settings))


def program(operator, skill, settings):
    result=yield from repaired_program(operator,skill,settings)
    phase=(result or {}).get("phase","")
    finished={"released","released after settling","released with low supported placement","both visually confirmed",
              "cups visually aligned","completed drawer push","visual displacement checked","pushed from visible handle"}
    operator.request_flux = getattr(operator, "request_flux", False) or bool(phase and phase not in finished)
    print(f"PHAIL camera route {skill} ended: {phase}; fallback requested={operator.request_flux}",flush=True)
    return result


# RESULTS.md documents the MuJoCo/MolmoSpaces bench even for reconstructed
# RoboLab optics. submitted-18/OFFICIAL-RESULTS.md identifies the separate
# standard RoboLab mug. Never grant new sprint routes access by inheritance.
MOLMO_SKILLS = frozenset({
    "stack", "yellow", "blue", "drawer", "toy", "bowl", "unstack_boxes",
    "nest_cups", "marker", "knife", "flip", "marker_bowl", "table_cups",
    "marker_beside", "basket", "unstack_cups", "sponge",
})


def allowed_route(observation):
    prompt = " ".join(str(observation.get(keys.PROMPT, "")).lower().split()).rstrip(".!?")
    if prompt == mug_router.PROMPT:
        skill, native = "red_mug", "robolab"
    else:
        skill = policy.ROUTES.get(prompt)
        if skill not in MOLMO_SKILLS:
            return None
        native = "molmo"
    try:
        images = [policy.rgb(observation[key]) for key in (keys.EXTERIOR, keys.EXTERIOR_2)]
        match = recorded_room(images)
    except (KeyError, TypeError, ValueError, OverflowError, cv2.error):
        return None
    if match and match[0] == native:
        return skill, match[1]
    return None


def guarded_infer(self, observation):
    # Recheck each observation before advancing even an existing generator or
    # mug session. Once evidence is lost, never resume stale controller state.
    if getattr(self, "_lab_fallback", False):
        return policy.original_infer(self, observation)
    route = allowed_route(observation)
    if route is None or route != getattr(self, "_native_route", route):
        self._lab_fallback = True
        return policy.original_infer(self, observation)
    self._native_route = route
    if route[0] == "red_mug":
        return mug_router.infer(self, observation)
    return policy.infer(self, observation)


policy.ObservationOperator = CameraOperator
policy.program = program
server.Flux3Session.infer = guarded_infer

if __name__ == "__main__":
    server.main()
