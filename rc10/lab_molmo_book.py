"""Handle the two Molmo book transfers with the existing observation operator."""
import numpy as np
from scipy.spatial.transform import Rotation

from lab_molmo_vision import TABLE, UP, center_of, norm, pen_grasp


def move(op, target, rotation, stride=.02, tol=.003, limit=72, *, bottle_carry=False):
    for index in range(limit):
        pose = op.site()
        delta = target - pose[:3, 3]
        gap = norm(delta)
        if bottle_carry:
            # A fully closed hand can read only about .90. Check the pinch
            # before accepting arrival as well as throughout the traverse.
            if not .30 < op.measured_grip < .88:
                raise ValueError(f"bottle pinch lost {op.measured_grip:.4f}")
            # About 70% of a step is visible at the next observation. Ramp
            # into the long carry and brake over the last 40 mm of travel.
            stride = min(.0145, .0095 + .001*index, .008 + .16*gap)
        if gap < tol and norm(pose[:3, :3]-rotation) < .045:
            return
        if op.ik_fail_run >= 4:
            break
        yield from op.step(pose[:3, 3]+delta*min(1., stride/max(gap, 1.e-7)), rotation)
    raise ValueError(f"pose residual {gap:.4f} m")


def transfer(op, views, bottle):
    book = center_of(views, "book", -.016, .054)
    if bottle:
        from lab_bottle_cap import bottle_cap
        cap = bottle_cap(views)
        grasp = cap - .013*UP
        closing = [0., 1.]
    else:
        grasp, axis = pen_grasp(views)
        closing = [-axis[1], axis[0]]
    if not .13 < norm(grasp[:2]-book[:2]) < .90:
        raise ValueError("book/source separation")
    rotation = op.down_rotation(closing)
    # Aim inside the near half of the cover. The tall bottle constrains
    # vertical reach at full extension.
    destination = book[:2] - ([.030, .047] if bottle else [.017, .012])
    print("Book transfer", grasp.round(5), destination.round(5), flush=True)
    yield from move(op, grasp+.085*UP, rotation, stride=.029, tol=.006)
    yield from move(op, grasp, rotation, stride=.012, tol=.002)
    for i in range(1, 9):
        op.grip = i/8.
        yield from op.step(grasp, rotation)
    yield from op.wait(4, rotation)
    start = op.site()[:3, 3]
    height = start[2] + (.062 if bottle else .138)
    yield from move(op, np.r_[start[:2], height], rotation, stride=.009)
    if not (.30 if bottle else .72) < op.measured_grip < .995:
        raise ValueError(f"grasp unconfirmed {op.measured_grip:.4f}")
    if not bottle:
        # Keep the lean along the long dimension of the book, taking the
        # shorter turn of the wrist.
        angle = np.arctan2(axis[0], axis[1])
        angle = (angle+np.pi/2) % np.pi - np.pi/2
        for step in np.linspace(0, angle, 15)[1:]:
            turn = Rotation.from_rotvec(step*UP).as_matrix() @ rotation
            yield from op.step(np.r_[start[:2], height], turn)
        rotation = turn
        height -= .045
    yield from move(op, np.r_[destination, height], rotation, stride=.017, bottle_carry=bottle)
    if op.measured_grip >= .995:
        raise ValueError("lost grasp during transfer")
    top = float(np.clip(book[2]-TABLE+.004, .015, .027))
    release = np.r_[destination, start[2]+top+(.005 if bottle else .010)]
    yield from move(op, release, rotation, stride=.005, tol=.0035)
    yield from op.wait(3, rotation)
    for opening in (.75, .5, .25, 0.):
        op.grip = opening
        yield from op.wait(2, rotation)
    yield from op.wait(3, rotation)
    yield from op.go(op.site()[:3, 3]+.078*UP, rotation, limit=18)
    return {"phase": "released"}
