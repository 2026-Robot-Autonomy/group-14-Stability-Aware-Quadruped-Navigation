"""Experiment 4: tracking with / without MRAC under pushes, a low-friction zone and 15% weaker motors."""
from __future__ import annotations

import argparse

import numpy as np

from experiments.common import load_policy, make_env, save_table, summarize
from experiments.metrics import compute_metrics
from integration.nav_stack import NavConfig, NavigationStack
from simulation.scenarios import scenario_D


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--policy", default=None)
    ap.add_argument("--motor-scale", type=float, default=0.85)
    args = ap.parse_args()
    pol = load_policy(args.policy)
    rows = []
    for seed in range(args.trials):
        for use in (False, True):
            sc = scenario_D(seed)
            env = make_env(sc, "height", False, 60.0, seed)
            env.reset(seed=seed)
            env.sim.torque_scale = args.motor_scale                      # model uncertainty
            cfg = NavConfig(mode="dp_mpc", use_mrac=use, max_time=45.0)
            # reset() inside run() calls sim.reset_randomization(); re-apply uncertainty through a wrapper
            orig = env._reset_internal
            def patched(seed_, options_, _o=orig, _env=env):
                r = _o(seed_, options_); _env.sim.torque_scale = args.motor_scale; return r
            env._reset_internal = patched
            log = NavigationStack(env, sc, cfg, pol).run()
            rows.append(dict(method="mrac" if use else "no_adaptation", seed=seed, **compute_metrics(log)))
    save_table(summarize(rows, ["method"]), "exp4_disturbance")


if __name__ == "__main__":
    main()
