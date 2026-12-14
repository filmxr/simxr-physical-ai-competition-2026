"""Interior grasps for upright, nested vessels on the RoboLab laboratory table."""
import numpy as np


def carry(b,turn,name,src,dst,grasp,drop,high,*,insert=False):
    # Closed jaws enter the mouth. The binary open command then presses
    # the backs of the fingers against the walls. Release by contracting.
    def go(stage,xy,z,grip,n):
        b.go(name+'_'+stage,np.r_[xy,z],turn,grip,n)
    go('align',src,high,1,44)
    go('entry',src,grasp,1,31)
    b.hold(name+'_seat',1,7)
    b.hold(name+'_expand',0,13)
    go('extract',src,grasp+.036,0,14)
    go('lift',src,high,0,21)
    n=max(32,int(np.ceil(np.linalg.norm(dst-src)*108)))
    go('carry',dst,high,0,n)
    if insert:
        # Step through the tight annular clearance before descending to
        # the floor. Search only near the mouth, with the jaws expanded.
        mouth = drop + .063
        go('lower',dst,mouth+.014,0,22)
        go('touch',dst,mouth-.005,0,11)
        for i in range(1,49):
            alpha = i/48
            theta = alpha*4*np.pi
            radius = .006*np.sin(np.pi*alpha)
            point = dst + radius*np.array([np.cos(theta),np.sin(theta)])
            go('center',point,mouth-.005-.006*alpha,0,1)
        go('ease',dst,drop,0,24)
    else:
        go('lower',dst,drop+.035,0,24)
        go('ease',dst,drop,0,14)
    b.hold(name+'_release',1,20 if insert else 10)
    go('withdraw',dst,high,1,26)


def separate(b,turn,center):
    # Extract the two inner cups individually. Stagger the landing
    # centers so each retreat has clearance from the previous rim.
    purple=center+[.018,.190]
    orange=center+[.021,.390]
    carry(b,turn,'purple',center,purple,.289,.279,.420)
    carry(b,turn,'orange',center,orange,.284,.280,.420)
    b.hold('open',0,11)
    return b.steps


def nest(b,turn,points):
    dst=points['bowl']
    # Preserve the hierarchy of visible aperture sizes. Drop each
    # floor just above support before retracting through the opening.
    # Avoid loading the closed fingertips against the floor. Pressing the
    # cup down at release displaces the previously seated vessels.
    for name,pick,release in [('blue',.302,.312),('orange',.300,.314),('yellow',.299,.317)]:
        carry(b,turn,name,points[name],dst,pick,release,.427,insert=name!='blue')
    b.hold('open',0,10)
    return b.steps
