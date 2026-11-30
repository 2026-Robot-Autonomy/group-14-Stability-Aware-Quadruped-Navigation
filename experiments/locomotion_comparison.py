"""Experiment 1: fixed trot vs A2C-adapted trot (velocity tracking, falls, energy, slip)."""
from __future__ import annotations

import argparse

import numpy as np

from config import GRAVITY
from experiments.common import load_policy, save_table, summarize
from experiments.metrics import vel_rmse
from reinforcement_learning.go1_env import EnvConfig, Go1LocomotionEnv
from simulation.terrain_generator import TerrainGenerator

COMMANDS = [(0.4, 0.0, 0.0), (0.7, 0.0, 0.0), (0.3, 0.2, 0.4), (0.5, -0.2, -0.3)]


def run(policy, terrain, seed, hold_s=6.0):
    cfg = EnvConfig(terrain_mode="height", external_command=True, randomize_physics=True, random_pushes=False,
                    episode_seconds=hold_s * len(COMMANDS) + 1)
    env = Go1LocomotionEnv(terrain=terrain, config=cfg, seed=seed)
    obs, _ = env.reset(seed=seed, options={"start": (-3.0, 0.0, 0.0)})
    V, D, power, slip, fell, dist0 = [], [], 0.0, [], False, env.last_state.pos[:2].copy()
    n = int(hold_s / cfg.policy_dt)
    for c in COMMANDS:
        env.set_command(c)
        for _ in range(n):
            a = policy(obs) if policy is not None else np.zeros(env.act_dim)
            obs, _, term, trunc, info = env.step(a)
            V.append(info["lin_vel_b"][:2]); D.append(np.array(c[:2]))
            power += info["power"] * cfg.policy_dt
            slip.append(info["slip"] / max(info["n_contact"], 1))
            if term:
                fell = True
                break
            if trunc:
                break
        if fell or trunc:
            break
    dist = float(np.linalg.norm(env.last_state.pos[:2] - dist0))
    return dict(vel_rmse=vel_rmse(np.array(V), np.array(D), 50) if len(V) > 60 else np.nan, fell=float(fell),
                slip=float(np.mean(slip)), cot=power / max(env.sim.total_mass * GRAVITY * max(dist, 1e-3), 1e-6))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--policy", default=None)
    args = ap.parse_args()
    pol = load_policy(args.policy)
    gen = TerrainGenerator(6, 3, 0.05)
    rows = []
    for seed in range(args.trials):
        rng = np.random.default_rng(100 + seed)
        for tname, terr in (("flat", gen.flat()), ("rough", gen.rough(rng, 0.03))):
            for ctrl, p in (("fixed_trot", None), ("a2c_trot", pol)):
                if ctrl == "a2c_trot" and pol is None:
                    continue
                rows.append(dict(terrain=tname, controller=ctrl, seed=seed, **run(p, terr, seed)))
    save_table(summarize(rows, ["terrain", "controller"]), "exp1_locomotion")


if __name__ == "__main__":
    main()
