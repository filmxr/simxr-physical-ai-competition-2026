"""Optional RC7 box transport. Reuse its room gate, rim estimation and pickup."""
import numpy as np


def unstack(op,cal,reverse):
    from lab_box_geometry import rim_fit,refine_extent
    yield from op.wait(10)
    fitted=rim_fit(op.shoulder_images,cal,reverse)
    if fitted is None:
        return {"phase":"stack rim lacks two-camera support"}
    fitted=refine_extent(fitted,op.shoulder_images,cal,reverse)
    upper,z,half=fitted
    axis=np.r_[np.cos(upper[2]),np.sin(upper[2]),0.]
    if np.dot(upper[:2],axis[:2])<0:
        axis=-axis
    # Reserve the far side of the table for release. The containers can
    # rotate during a rim lift. Clear both projected half-widths before
    # descending, even if the near side of the lower container is hidden.
    sign = 1. if upper[1]<0 else -1.
    extent = max(.208,float(abs(axis[1])*half[0]+abs(axis[0])*half[1]))
    distance = 2*extent+.068
    goal = np.r_[np.clip(upper[0],.46,.60),upper[1]+sign*distance]
    if (extent>.265 or abs(goal[1])>.39 or not .995<z<1.091 or
            not .31<upper[0]<.69 or abs(upper[1])>.40):
        return {"phase":"no supported place beyond stacked rims"}
    rotation=op.down_rotation(axis)
    tip=np.r_[upper[:2],z-.021]-(half[0]-.002)*axis
    print("Lab fit boxes",upper.round(4),round(z,4),half.round(4),goal.round(4),flush=True)
    yield from op.go(tip+[0,0,.12],rotation)
    pick=tip+[0,0,op.site()[2,3]-op.finger_bottom()]
    if (yield from op.go(pick,rotation,tol=.005))>.016:
        return {"phase":"near rim unreachable"}
    op.grip=1.
    yield from op.wait(18,rotation)
    origin=op.site()[:3,3].copy()
    yield from op.go(pick+[0,0,.105],rotation,tol=.006)
    rise=op.site()[2,3]-origin[2]
    held=rim_fit(op.shoulder_images,cal,reverse,near=fitted,lift=rise)
    if rise<.060 or held is None:
        return {"phase":"lift unconfirmed"}
    carry=op.site()[:3,3]+np.r_[goal-held[0][:2],0.]
    if (yield from op.go(carry,rotation,tol=.006,limit=58))>.014:
        return {"phase":"carry incomplete"}
    # Stop above the table, avoiding pressure on the lower rim if a
    # partially occluded fit overestimates the available space.
    release=carry-[0,0,rise+(z-.750)/2-.022]
    if (yield from op.go(release,rotation,tol=.006,limit=30))>.016:
        return {"phase":"lowering obstructed"}
    op.grip=0.
    yield from op.wait(15,rotation)
    yield from op.go(op.site()[:3,3]+[0,0,.12],rotation)
    yield from op.wait(24,rotation)
    return {"phase":"released"}


def install():
    import lab_box_geometry
    import lab_repair
    if "unstack_boxes" not in lab_repair.MOLMO_SKILLS:
        raise ValueError("enable unstack_boxes first")
    from stack_side import unstack
    lab_box_geometry.unstack=unstack
