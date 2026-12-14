"""Add experimentally checked routes to the existing seven-controller candidate."""
import json
from pathlib import Path

import numpy as np

import policy as core
from lab_skills_extra import move_marker, nest_cups, put_blocks_in_bowl, unstack_boxes


ROOT = Path(__file__).parent
BOWL = json.loads((ROOT / "astra63-bowl-visual.json").read_text())
core.CALIBRATION.update(json.loads((ROOT / "calibration-extra.json").read_text()))
core.ROUTES.update({
    "put the blocks in the bowl": "bowl",
    "unstack the boxes on the table": "unstack_boxes",
    "stack the cups inside the bowl": "nest_cups",
    "move the marker forward": "marker",
})
original_program = core.program


def routed_program(operator, skill, calibration):
    shoulders = calibration["shoulders"]
    if skill == "bowl":
        return put_blocks_in_bowl(operator, shoulders, 1, BOWL)
    if skill == "unstack_boxes":
        return unstack_boxes(operator, shoulders, 1)
    if skill == "nest_cups":
        return nest_cups(operator, shoulders, 1)
    if skill == "marker":
        mount = np.asarray(calibration["wrist_mount"]), calibration["wrist_fov"]
        return move_marker(operator, shoulders, 1, mount)
    return original_program(operator, skill, calibration)


def program(operator, skill, calibration):
    print(f"PHAIL lab route selected: {skill}", flush=True)
    result = yield from routed_program(operator, skill, calibration)
    phase = result.get("phase", "unknown") if isinstance(result, dict) else "unknown"
    print(f"PHAIL lab route {skill} ended: {phase}", flush=True)
    return result


core.program = program

if __name__ == "__main__":
    core.server.main()
