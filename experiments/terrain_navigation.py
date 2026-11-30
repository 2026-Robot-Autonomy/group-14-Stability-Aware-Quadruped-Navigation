"""Experiments 2 & 3: (2) greedy vs DP+MPC on the obstacle course, (3) foothold strategies on uneven terrain."""
from __future__ import annotations

import argparse

from experiments.common import load_policy, run_nav, save_table, summarize
from integration.nav_stack import NavConfig
from simulation.scenarios import scenario_B, scenario_C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--policy", default=None)
    args = ap.parse_args()
    pol = load_policy(args.policy)

    rows = []
    for seed in range(args.trials):
        for mode in ("greedy", "dp_mpc"):
            log = run_nav(scenario_C(seed), NavConfig(mode=mode, max_time=50.0), "height", pol, False, seed)
            rows.append(dict(experiment="navigation", method=mode, seed=seed, **log["metrics"]))
    save_table(summarize(rows, ["experiment", "method"]), "exp2_navigation")

    rows = []
    for seed in range(args.trials):
        for tm in ("none", "height", "foothold"):
            log = run_nav(scenario_B(seed), NavConfig(mode="dp_mpc", max_time=60.0), tm, pol, False, seed)
            rows.append(dict(experiment="foothold", method=tm, seed=seed, **log["metrics"]))
    save_table(summarize(rows, ["experiment", "method"]), "exp3_terrain")


if __name__ == "__main__":
    main()
