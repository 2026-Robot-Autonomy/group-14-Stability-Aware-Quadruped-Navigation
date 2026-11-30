"""Shared helpers for all experiment scripts."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

from config import RESULTS_DIR, ensure_results_dirs
from experiments.metrics import compute_metrics
from integration.nav_stack import NavConfig, NavigationStack
from reinforcement_learning.actor_critic import LoadedPolicy
from reinforcement_learning.go1_env import EnvConfig, Go1LocomotionEnv

DEFAULT_POLICY = RESULTS_DIR / "logs" / "a2c_go1_cuda.pt"


def load_policy(path=None):
    path = Path(path) if path else DEFAULT_POLICY
    if not path.is_file():
        raise FileNotFoundError(f"Policy checkpoint not found: {path}")
    print(f"Loading policy: {path.resolve()}")
    return LoadedPolicy(path)


def make_env(scenario, terrain_mode: str = "height", randomize: bool = False, max_time: float = 60.0, seed: int = 0):
    cfg = EnvConfig(terrain_mode=terrain_mode, external_command=True, randomize_physics=randomize,
                    random_pushes=False, episode_seconds=max_time)
    env = Go1LocomotionEnv(
        terrain=scenario.terrain,
        config=cfg,
        seed=seed,
        start=scenario.start
        )
    env.set_disturbances(scenario.disturbances)
    return env


def run_nav(scenario, nav_cfg: NavConfig, terrain_mode="height", policy=None, randomize=False, seed=0) -> dict:
    env = make_env(scenario, terrain_mode, randomize, nav_cfg.max_time + 5, seed)
    env.reset(seed=seed, options={"start": scenario.start})
    log = NavigationStack(env, scenario, nav_cfg, policy).run()
    log["metrics"] = compute_metrics(log)
    return log


def summarize(rows: list[dict], group_keys: list[str]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    return df.groupby(group_keys).mean(numeric_only=True).reset_index()


def save_table(df: pd.DataFrame, name: str) -> Path:
    ensure_results_dirs()
    p = RESULTS_DIR / "logs" / f"{name}.csv"
    df.to_csv(p, index=False)
    print(df.to_string(index=False))
    return p
