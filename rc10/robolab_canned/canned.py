"""Separate visual route for the raised soup, carton and three visible cans."""
import numpy as np

if __package__:
    from .controller import match, observe, trajectory
else:
    from controller import match, observe, trajectory

PACK = 'Pack canned foods into the bin'
ROUTES = frozenset((PACK,))


def plan(prompt, images):
    """The low soup arrangement has no paired verdict and must abstain."""
    if not isinstance(prompt,str) or prompt not in ROUTES:
        raise ValueError('Unsupported instruction')
    pair, swapped = observe(images)
    landmarks, scores = {}, {}

    def see(name):
        point, scores[name] = match(pair,name)
        landmarks[name] = point.tolist()
        return point[:2]

    soup = see('soup')
    if not .127 <= landmarks['soup'][2] <= .149:
        raise ValueError('Expected raised soup')
    pudding, meat = see('pudding'), see('meat')
    if np.linalg.norm(soup-pudding) > .036:
        raise ValueError('Inconsistent raised soup and support')
    blue = see('blue')
    goal = see('bin') + [.248,.150]
    picks = [
        ('soup',soup,.243,0,goal+[.020,-.043],.362),
        ('meat',meat,.190,0,goal+[-.054,.070],.360),
        ('blue',blue,.157,0,goal+[-.162,.017],.248),
    ]
    info = dict(swapped=swapped,landmarks=landmarks,scores=scores,seconds=240,
                items=[p[0] for p in picks], goals=[p[4].tolist() for p in picks])
    return info, trajectory(picks,240)
