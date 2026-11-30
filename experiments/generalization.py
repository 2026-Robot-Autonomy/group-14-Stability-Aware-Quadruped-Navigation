"""Experiment 6: training-distribution terrain vs unseen terrain / physics."""
from __future__ import annotations

import argparse

import numpy as np

from experiments.common import load_policy, save_table, summarize
from reinforcement_learning.domain_randomization import DRConfig
from reinforcement_learning.go1_env import EnvConfig, Go1LocomotionEnv
from simulation.terrain_generator import TerrainGenerator

SETTINGS = {   # name: (difficulty, DR config)
    "train_like": (0.5, DRConfig()),
    "unseen_hard": (1.0, DRConfig(friction=(0.25, 0.4), mass_scale=(1.3, 1.5), motor_scale=(0.8, 0.9))),
}


def episode(policy, setting, seed, seconds=8.0):
    diff, dr = SETTINGS[setting]
    cfg = EnvConfig(difficulty=diff, dr=dr, terrain_mode="height", randomize_physics=True, random_pushes=False,
                    external_command=True, episode_seconds=seconds)
    rng_seed = 5000 + seed      # terrain seeds disjoint from training seeds
    env = Go1LocomotionEnv(config=cfg, seed=rng_seed)
    obs, _ = env.reset(seed=rng_seed, options={"command": (0.5, 0.0, 0.0), "start": (0.0, 0.0, 0.0)})
    errs, fell = [], False
    while True:
        a = policy(obs) if policy is not None else np.zeros(env.act_dim)
        obs, _, term, trunc, info = env.step(a)
        errs.append(np.linalg.norm(info["lin_vel_b"][:2] - np.array([0.5, 0.0])))
        if term:
            fell = True
        if term or trunc:
            break
    return dict(fell=float(fell), vel_rmse=float(np.sqrt(np.mean(np.square(errs)))), survived_s=info["time"],
                forward_m=float(info["pos"][0]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--policy", default=None)
    args = ap.parse_args()
    pol = load_policy(args.policy)
    rows = []
    for setting in SETTINGS:
        for ctrl, p in (("fixed_trot", None), ("a2c_trot", pol)):
            if ctrl == "a2c_trot" and pol is None:
                continue
            for s in range(args.trials):
                rows.append(dict(setting=setting, controller=ctrl, seed=s, **episode(p, setting, s)))
    save_table(summarize(rows, ["setting", "controller"]), "exp6_generalization")


if __name__ == "__main__":
    main()
