"""Fit a single transparent bin in stereo, then slide it using the inner wall."""
import cv2
import numpy as np
from scipy.optimize import least_squares
from lab_skills import project
from ..common import TABLE, UP, move

# The transfer-table bin has a short half-width near 156 mm.
CORNERS = np.array([[-1,-1], [-1,1], [1,1], [1,-1]])
S = np.linspace(.08, .92, 12)[None, :, None]


def outline(p):
    x, y, angle, height, a, b = p
    c, s = np.cos(angle), np.sin(angle)
    corners = ((CORNERS * [a, b]) @ [[c, s], [-s, c]] + [x, y])[:, None, :]
    floor = np.c_[corners[:, 0], np.full(4, TABLE)][:, None, :]
    rim = floor + height*UP
    return np.vstack([v*(1-S)+w*S for v, w in (
        (rim, np.roll(rim, 1, axis=0)), (floor, rim), (floor, np.roll(floor, 1, axis=0))
    )]).reshape(-1, 3)


def bin_pose(views):
    # Score the entire rectangular prism including uprights. A broad wall
    # edge or the top of a stack alone cannot substantiate a single bin.
    maps = []
    for rgb, cam in views:
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(cv2.GaussianBlur(gray, (3,3), 0), 9, 23)
        dist = cv2.distanceTransform((edges == 0).astype('uint8'), cv2.DIST_L2, 5)
        maps.append((rgb, cam, dist))

    def error(p):
        pts = outline(p)
        out = []
        for image, camera, dt in maps:
            u, v = project(pts, image, camera).T
            x, y = u.astype(int), v.astype(int)
            if np.any((x<0)|(x>=dt.shape[1]-1)|(y<0)|(y>=dt.shape[0]-1)):
                x, y = x.clip(0, dt.shape[1]-2), y.clip(0, dt.shape[0]-2)
                u, v = u.clip(x,x+1), v.clip(y,y+1)
            dx, dy = u-x, v-y
            d = (dt[y,x]*(1-dx)+dt[y,x+1]*dx)*(1-dy)+(dt[y+1,x]*(1-dx)+dt[y+1,x+1]*dx)*dy
            out.append(d)
        return np.concatenate(out)

    # Narrow family of known bin dimensions and orientations. Require
    # independent pixel support before making any motion.
    lo = [.38, -.30, .91, .126, .135, .175]
    hi = [.56, -.10, 1.48, .171, .173, .210]
    starts = [[x, y, a, .145, .155, .193]
              for x in (.45,.48) for y in (-.22,-.19) for a in (1.14,1.24)]
    best = min(starts, key=lambda p: np.minimum(error(p),9).mean())
    fit = least_squares(error, best, bounds=(lo,hi), loss='soft_l1', f_scale=3., max_nfev=36)
    per_edge = fit.fun.reshape(2,12,-1)
    support = np.mean(per_edge < 3.2, axis=2)
    if (np.max(np.median(per_edge, axis=(1,2))) > 3.0 or
            min((support[:, :4] > .45).sum(axis=1)) < 3 or
            min((support[:, 4:8] > .45).sum(axis=1)) < 2):
        raise ValueError('single bin outline not confirmed')
    return fit.x


def translate(op, views):
    x, y, angle, height, half, _ = bin_pose(views)
    # Line of action through the centre limits yaw even on an oblique wall.
    # Work inside the bin, where the base of the wrist clears the rim.
    rot = op.down_rotation([np.sin(angle), -np.cos(angle)])
    wall = y+(half-.006)/np.sin(angle)
    above = np.array([x, wall-.095, TABLE+height+.099])
    print('Bin', np.round([x,y,angle,height,half,wall],5), flush=True)
    yield from move(op, above, rot, stride=.026, tol=.006)
    op.grip = 1.
    yield from op.wait(6, rot)
    start = np.array([x, wall-.075, TABLE+.091])
    yield from move(op, start, rot, stride=.014)
    if op.measured_grip < .9:
        raise ValueError('fingers not closed')
    # Back off before lifting to avoid hooking the thin lip.
    end = np.r_[x, wall+.146, start[2]]
    yield from move(op, end, rot, stride=.004, tol=.004, limit=105)
    yield from move(op, end-[0., .090, 0.], rot, stride=.010)
    yield from move(op, op.site()[:3, 3]+.175*UP, rot)
    op.grip = 0.
    yield from op.wait(4, rot)
