"""Axis-aligned box obstacles + helpers (XML, circle cover for MPC)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class Obstacle:
    cx: float
    cy: float
    hx: float          # half sizes
    hy: float
    hz: float = 0.20

    def to_xml(self, name: str, z_ground: float) -> str:
        return (f'<geom name="{name}" type="box" pos="{self.cx} {self.cy} {z_ground + self.hz}" '
                f'size="{self.hx} {self.hy} {self.hz}" rgba="0.85 0.35 0.2 1" '
                f'friction="1.0 0.005 0.0001"/>')


def obstacle_circles(obstacles: Sequence[Obstacle]) -> np.ndarray:
    """Cover every box by discs -> array (K,3) of [cx, cy, r]."""
    out = []
    for ob in obstacles:
        long_half, short_half = max(ob.hx, ob.hy), min(ob.hx, ob.hy)
        n = max(1, int(np.ceil(long_half / short_half)))
        piece = long_half / n
        r = float(np.hypot(short_half, piece))
        for j in range(n):
            t = -long_half + (2 * j + 1) * piece
            if ob.hx >= ob.hy:
                out.append([ob.cx + t, ob.cy, r])
            else:
                out.append([ob.cx, ob.cy + t, r])
    return np.asarray(out, float).reshape(-1, 3)


def default_obstacle_course() -> list[Obstacle]:
    """Fixed course for Environment C (start (-5,0) -> goal (5,0)); a straight line is blocked."""
    return [Obstacle(-3.0, 0.0, 0.25, 0.60), Obstacle(-1.5, 1.0, 0.30, 0.50),
            Obstacle(-1.2, -1.3, 0.30, 0.70), Obstacle(0.5, 0.2, 0.30, 0.80),
            Obstacle(2.0, -0.9, 0.25, 0.90), Obstacle(2.2, 2.0, 0.30, 0.50),
            Obstacle(3.5, 0.3, 0.25, 0.50)]


def random_obstacles(rng: np.random.Generator, n: int, x_range, y_range, size_range=(0.2, 0.5),
                     keep_out: Sequence[tuple[float, float, float]] = ()) -> list[Obstacle]:
    obs: list[Obstacle] = []
    tries = 0
    while len(obs) < n and tries < 500:
        tries += 1
        cx, cy = rng.uniform(*x_range), rng.uniform(*y_range)
        hx, hy = rng.uniform(*size_range, size=2)
        if any(np.hypot(cx - kx, cy - ky) < kr + max(hx, hy) for kx, ky, kr in keep_out):
            continue
        if any(abs(cx - o.cx) < hx + o.hx + 0.9 and abs(cy - o.cy) < hy + o.hy + 0.9 for o in obs):
            continue
        obs.append(Obstacle(float(cx), float(cy), float(hx), float(hy)))
    return obs
