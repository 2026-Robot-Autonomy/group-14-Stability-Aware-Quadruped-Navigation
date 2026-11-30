"""Demonstration trajectories (position + velocity) for GMM/GMR/SEDS."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Demo:
    t: np.ndarray       # (T,)
    x: np.ndarray       # (T,2)
    xd: np.ndarray      # (T,2)


def min_jerk(tau: np.ndarray) -> np.ndarray:
    return 10 * tau ** 3 - 15 * tau ** 4 + 6 * tau ** 5


def demo_from_path(path: np.ndarray, duration: float, dt: float = 0.05) -> Demo:
    """Time-parameterise a geometric path with a minimum-jerk speed profile."""
    seg = np.hypot(*np.diff(path, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    t = np.arange(0.0, duration + 1e-9, dt)
    u = min_jerk(np.clip(t / duration, 0, 1)) * s[-1]
    x = np.stack([np.interp(u, s, path[:, 0]), np.interp(u, s, path[:, 1])], 1)
    xd = np.gradient(x, dt, axis=0)
    return Demo(t, x, xd)


def synthetic_demos(n: int = 8, goal=(5.0, 0.0), seed: int = 0, duration: float = 10.0) -> list[Demo]:
    """Curved reaching motions around an (implicit) obstacle: start scattered, same goal."""
    rng = np.random.default_rng(seed)
    goal = np.asarray(goal, float)
    demos = []
    for _ in range(n):
        start = np.array([-5.0 + rng.normal(0, 0.3), rng.uniform(-1.5, 1.5)])
        s = np.linspace(0, 1, 120)
        bulge = rng.choice([-1, 1]) * rng.uniform(0.6, 1.4)
        line = start[None, :] + s[:, None] * (goal - start)[None, :]
        line[:, 1] += bulge * np.sin(np.pi * s) * (1 - s)
        line += rng.normal(0, 0.01, line.shape)
        demos.append(demo_from_path(line, duration * rng.uniform(0.9, 1.1)))
    return demos


def demos_from_planner(planner, starts, goal, duration: float = 10.0) -> list[Demo]:
    return [demo_from_path(planner.plan(s, goal), duration) for s in starts]


def stack_demos(demos: list[Demo]):
    X = np.concatenate([d.x for d in demos])
    Xd = np.concatenate([d.xd for d in demos])
    return X, Xd
