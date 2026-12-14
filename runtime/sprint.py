"""Run verified sprint routes on the existing FLUX serving interface."""
from importlib import import_module
import json
import os
from pathlib import Path

import numpy as np

import expanded
import policy as core


ROOT = Path(__file__).parent
CATALOG = {
    "table_cups": ("stack the cups", "stack_table_cups"),
    "unstack_cups": ("unstack the cups", "unstack_cups"),
    "sponge": ("remove the sponge from the drawer", "sponge_out_of_drawer"),
    "knife": ("put the knife in the cup", "knife_in_cup"),
    "flip": ("flip the cup over", "flip_cup"),
    "fork_drawer": ("put the fork inside the open drawer", "fork_in_drawer"),
    "knife_drawer": ("put the knife in the drawer", "knife_in_drawer"),
    "bottle_box": ("pick up the bottle from the box and put it on the table", "bottle_out_of_box"),
    "marker_beside": ("put the marker beside the mug", "marker_beside_mug"),
    "marker_bowl": ("put the marker in the bowl", "marker_in_bowl"),
    "basket": ("remove the cube from the basket", "cube_out_of_basket"),
}
calibration = json.loads((ROOT / "calibration-sprint.json").read_text())
functions = {}
for skill, values in calibration.items():
    prompt, name = CATALOG[skill]
    module = import_module(f"lab_sprint_{skill}")
    functions[skill] = getattr(module, name)
    core.ROUTES[prompt] = skill
    core.CALIBRATION[skill] = values
# Only the explicit top-drawer command matches the old upper-drawer setup.
for prompt, route in list(core.ROUTES.items()):
    if route in {"cube", "lego"} and route not in functions:
        del core.ROUTES[prompt]

original_program = core.program


class SprintOperator(core.ObservationOperator):
    def __init__(self, settings):
        super().__init__(settings)
        self.steps = 0
        self.pad_depth = np.asarray(settings["marker_pad_depth"]) if "marker_pad_depth" in settings else None

    def finger_bottom(self):
        if self.pad_depth is not None:
            site = self.site()
            if site[2, 2] < -.998:
                grip, depth = self.pad_depth.T
                return float(site[2, 3] - np.interp(self.measured_grip, grip, depth))
        return super().finger_bottom()

    def step(self, position, rotation):
        self.steps += 1
        yield from super().step(position, rotation)


core.ObservationOperator = SprintOperator


def program(operator, skill, settings):
    if skill not in functions:
        return (yield from original_program(operator, skill, settings))
    print(f"PHAIL lab route selected: {skill}", flush=True)
    shoulders = settings["shoulders"]
    if skill in {"knife_drawer", "fork_drawer"}:
        result = yield from functions[skill](operator, shoulders, None, 1, False)
    elif skill == "sponge":
        wrist = (np.asarray(settings["wrist_mount"]), float(settings["wrist_fov"]))
        result = yield from functions[skill](
            operator, shoulders, wrist, lambda: [operator.last_obs[k] for k in shoulders]
        )
    elif skill in {"basket", "unstack_cups"}:
        wrist = (np.asarray(settings["wrist_mount"]), float(settings["wrist_fov"]))
        result = yield from functions[skill](operator, shoulders, wrist)
    elif skill == "bottle_box":
        wrist = (np.asarray(settings["wrist_mount"]), float(settings["wrist_fov"]))
        result = yield from functions[skill](operator, shoulders, 1, wrist)
    elif skill in {"marker_bowl", "marker_beside"}:
        def frames():
            latest = operator.last_obs
            return {name: latest[name] for name in shoulders}

        result = yield from functions[skill](operator, shoulders, frames)
    else:
        result = yield from functions[skill](operator, shoulders, 1)
    if skill == "bottle_box" and os.environ.get("PHAIL_DEBUG_BOTTLE") == "1":
        print("PHAIL bottle diagnostic " + json.dumps(result, default=lambda x: x.item()), flush=True)
    phase = result.get("phase", "unknown")
    print(f"PHAIL lab route {skill} ended: {phase}", flush=True)
    return result


core.program = program

if __name__ == "__main__":
    expanded.core.server.main()
