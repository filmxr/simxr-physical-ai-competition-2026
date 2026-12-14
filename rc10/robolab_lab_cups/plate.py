"""Support the far rim on the worktop while turning the plate."""
import numpy as np
from .controller import rot,DOWN


def turn_over(b,xy,yaw=-12):
    level=rot('z',yaw)@rot('x',-90)@DOWN
    axis=level[:,2]
    # Pitch the wrist above the table so the lower fingertip can run
    # along the surface beneath the raised rim.
    approach=rot('z',yaw)@rot('x',-68)@DOWN
    near=np.r_[xy,.156]-.122*axis
    away=near-.070*axis
    b.tip('align',away+[0,0,.174],approach,0,65)
    b.tip('descend',away,approach,0,36)
    b.tip('insert',near,approach,0,31)
    b.hold('seat',0,6)
    b.hold('close',1,23)
    # A vertical lift loses the rim before a free-space roll can begin.
    # Follow the supported arc immediately and push beyond vertical.
    for i in range(1,63):
        f=i/62
        a=np.deg2rad(112*f)
        advance=.246*(1-np.cos(a))
        rise=.230*np.sin(a)-.026*(1-np.cos(a))
        point=near+axis*advance+[0,0,rise]
        turn=rot('z',yaw)@rot('x',-68+76*f)@DOWN
        b.tip('tip',point,turn,1,1)
    b.hold('finish',1,12)
    b.tip('clear',point+[0,0,.085],turn,1,18)
    b.hold('release',0,16)
    b.go('retreat',b.pos-.14*axis,turn,0,23)
    return b.steps
