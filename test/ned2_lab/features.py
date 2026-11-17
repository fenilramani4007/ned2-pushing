"""What the policy sees and what it outputs.

Observation (taken once per photo): puck and tip positions expressed in the
'path frame' at the puck's progress s (x = along the line, y = sideways).
The tip is described relative to the object's EDGE (direction + gap), not its
centre, so demos with a small and a big object teach the same skill.
Action: the next MOVES_PER_LOOK tool moves (each dx, dy, also in the path frame).
A move of (0, 0) means 'stop and look again'.
"""
import numpy as np

import config as C

K = C.MOVES_PER_LOOK
OBS_DIM = 9


def observation(puck, tip, path, s, r_obj):
    R = path.frame(s)
    lateral = (R @ (puck - path.point(s)))[1]
    to_look = R @ (path.point(s + C.LOOKAHEAD) - puck)
    rel = tip - puck
    dist = np.linalg.norm(rel)
    gap = dist - (r_obj + C.TIP_RADIUS)            # 0 = tip touches the object's edge
    tip_edge = R @ (rel / (dist + 1e-9)) * gap     # tip seen from the nearest point of the object's edge
    t_ahead = R @ path.tangent(s + 2 * C.LOOKAHEAD)
    remaining = min(path.length - s, 0.10)
    return np.array([lateral, *to_look, *tip_edge, *t_ahead, remaining, gap])


def push_direction(puck, path, s):
    target = path.goal if path.length - s < C.LOOKAHEAD else path.point(s + C.LOOKAHEAD)
    d = target - puck
    return d / (np.linalg.norm(d) + 1e-9)


def behind_point(puck, path, s, r_obj):
    """Where to put the tip so that pushing forward moves the puck towards the line ahead."""
    return puck - push_direction(puck, path, s) * (r_obj + C.TIP_RADIUS + 0.012)


def needs_replacing(tip, puck, path, s, r_obj):
    """Tip too far from the puck, or on the wrong side of it -> place it behind again."""
    rel = tip - puck
    far = np.linalg.norm(rel) > r_obj + C.TIP_RADIUS + 0.025
    in_front = np.dot(rel, push_direction(puck, path, s)) > 0
    return far or in_front


def clip(step, max_step=C.STEP):
    n = np.linalg.norm(step)
    return step if n <= max_step else step * (max_step / n)


def moves_to_label(moves, path, s):
    R = path.frame(s)
    out = np.zeros((K, 2))
    for i, m in enumerate(moves[:K]):
        out[i] = R @ clip(np.asarray(m))
    return out.ravel()


def label_to_moves(label, path, s, min_move=0.002):
    """Policy output -> list of world-frame moves; stops at the first 'tiny' move."""
    R = path.frame(s)
    moves = []
    for m in np.asarray(label).reshape(K, 2):
        if np.linalg.norm(m) < min_move:
            break
        moves.append(clip(R.T @ m))
    return moves


def build_dataset(demos, path=None):
    """demos: list of dicts with per-photo arrays puck (N,2), tip (N,2), moves (N,K,2), n_moves (N,)
    and obj_radius (the size of the object used in that demo - demos may mix objects)."""
    X, Y = [], []
    for d in demos:
        r_obj = float(d.get("obj_radius", C.PUCK_RADIUS))
        # every demo carries the line it was recorded on, so demos from many patterns can be mixed
        if "path_pts" in d:
            from path_utils import PushPath
            p = PushPath(d["path_pts"], smooth=1)
        elif path is not None:
            p = path
        else:
            raise ValueError("demo has no path_pts and no path was given")
        s = None
        for puck, tip, moves, n in zip(d["puck"], d["tip"], d["moves"], d["n_moves"]):
            s, _ = p.project(puck, s)
            if n == 0:
                continue
            X.append(observation(puck, tip, p, s, r_obj))
            Y.append(moves_to_label(moves[:int(n)], p, s))
    return np.array(X), np.array(Y)
