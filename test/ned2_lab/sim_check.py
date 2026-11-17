"""Offline check of the learning pipeline (no robot): python sim_check.py
Simulates the same look -> place -> 4 moves cycle as step6/step8, with a scripted
'expert' in place of you. Shows that a policy trained on a few demos reaches the goal."""
import copy

import numpy as np

import config as C
import policy as P
from features import (K, behind_point, build_dataset, clip, label_to_moves, needs_replacing,
                      observation, push_direction)
from path_utils import PushPath, figure_eight_like

R_P = C.TIP_RADIUS
TRAIN_RADII = (0.015, 0.020, 0.025)      # objects used for the demos
TEST_RADII = (0.012, 0.030)              # NEW sizes, never seen in training


class Sim:
    def __init__(self, path, rng, r_obj=C.PUCK_RADIUS, slip=0.25):
        self.path, self.rng, self.slip, self.r_obj = path, rng, slip, r_obj

    def reset(self):
        self.puck = self.path.start + self.rng.normal(0, 0.004, 2)
        self.tip, self.s = None, None
        self.s, _ = self.path.project(self.puck)

    def push(self, step):
        start = self.tip.copy()
        for k in range(1, 11):
            self.tip = start + step * k / 10
            d = self.puck - self.tip
            dist = np.linalg.norm(d)
            if dist < self.r_obj + R_P:
                p = (self.r_obj + R_P - dist) * d / (dist + 1e-9)
                self.puck = self.puck + p + self.rng.normal(0, self.slip, 2) * np.linalg.norm(p)

    def look(self):
        self.s, dist = self.path.project(self.puck, self.s)
        return self.puck + self.rng.normal(0, 0.002, 2), dist   # 2 mm camera noise


def expert_moves(sim):
    """Plan K moves by trying them on a copy of the world (stands in for a human)."""
    w = copy.deepcopy(sim)
    moves = []
    for _ in range(K):
        d = push_direction(w.puck, w.path, w.path.project(w.puck, w.s)[0])
        contact = w.puck - d * (w.r_obj + R_P - 0.002)
        m = clip(contact + d * C.STEP - w.tip)
        w.push(m); moves.append(m)
    return moves


def episode(sim, controller, log=None, max_looks=60):
    sim.reset()
    for _ in range(max_looks):
        puck, dist = sim.look()
        if np.linalg.norm(sim.puck - sim.path.goal) < C.GOAL_TOL:
            return True
        if dist > C.OFF_PATH_TOL:
            return False
        if sim.tip is None or needs_replacing(sim.tip, puck, sim.path, sim.s, sim.r_obj):
            sim.tip = behind_point(puck, sim.path, sim.s, sim.r_obj)
        tip0 = sim.tip.copy()
        moves = controller(sim, puck, tip0)
        for m in moves:
            sim.push(m)
        if log is not None:
            pad = np.zeros((K, 2)); pad[:len(moves)] = moves[:K]
            for k, v in zip(("puck", "tip", "moves", "n_moves"), (puck, tip0, pad, len(moves))):
                log[k].append(v)
    return False


def record(sim, controller):
    log = {"puck": [], "tip": [], "moves": [], "n_moves": []}
    episode(sim, controller, log)
    return {**{k: np.array(v) for k, v in log.items()}, "obj_radius": sim.r_obj}


def make_policy(model):
    return lambda s, puck, tip0: label_to_moves(
        P.act(model, observation(puck, tip0, s.path, s.s, s.r_obj)), s.path, s.s)


def success(path, rng, r, controller, n=30):
    sim = Sim(path, rng, r)
    return np.mean([episode(sim, controller) for _ in range(n)])


def main(demos_per_object=3, seed=0):
    rng = np.random.default_rng(seed)
    path = PushPath.from_waypoints(figure_eight_like()[::40])
    expert = lambda s, puck, tip0: expert_moves(s)
    print(f"line length {path.length*100:.0f} cm")
    demos = [record(Sim(path, rng, r), expert) for r in TRAIN_RADII for _ in range(demos_per_object)]
    X, Y = build_dataset(demos, path)
    pol = make_policy(P.train(X, Y))
    print(f"trained on objects {[round(r*2000) for r in TRAIN_RADII]} mm wide, {len(demos)} demos, {len(X)} photos")
    for r in TRAIN_RADII + TEST_RADII:
        tag = "seen" if r in TRAIN_RADII else "NEW "
        print(f"  {tag} object {r*2000:.0f} mm: expert {success(path, rng, r, expert, 15):.0%}, "
              f"policy {success(path, rng, r, pol):.0%}")


def dagger(rounds=4, runs_per_round=3, seed=0):
    """Like step8 --correct: run the policy, the expert labels every photo, retrain.
    Each run uses a random training-size object."""
    rng = np.random.default_rng(seed)
    path = PushPath.from_waypoints(figure_eight_like()[::40])
    expert = lambda s, puck, tip0: expert_moves(s)
    demos = [record(Sim(path, rng, r), expert) for r in TRAIN_RADII for _ in range(3)]
    for r in range(rounds + 1):
        X, Y = build_dataset(demos, path)
        pol = make_policy(P.train(X, Y))
        new = np.mean([success(path, rng, t, pol, 15) for t in TEST_RADII])
        print(f"round {r}: {len(demos)} demo files, success on NEW sizes {new:.0%}")
        for _ in range(runs_per_round):
            sim = Sim(path, rng, float(rng.choice(TRAIN_RADII)))
            log = {"puck": [], "tip": [], "moves": [], "n_moves": []}
            def corrected(s, puck, tip0, log=log):
                good = expert_moves(s)                    # what the human would do
                pad = np.zeros((K, 2)); pad[:len(good)] = good
                for k, v in zip(("puck", "tip", "moves", "n_moves"), (puck, tip0, pad, len(good))):
                    log[k].append(v)
                return pol(s, puck, tip0)                 # but the policy acts
            episode(sim, corrected)
            demos.append({**{k: np.array(v) for k, v in log.items()}, "obj_radius": sim.r_obj})


if __name__ == "__main__":
    main()
    print("--- with corrections (like step8 --correct) ---")
    dagger()
