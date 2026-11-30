"""Terrain-aware cost maps for the DP planner:
c(s,a) = w_d c_dist + w_h c_height + w_s c_slope + w_o c_obstacle (+ w_mu c_friction)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from config import ROBOT_RADIUS
from simulation.terrain_generator import Terrain


@dataclass
class CostWeights:
    w_d: float = 1.0
    w_h: float = 6.0
    w_s: float = 3.0
    w_o: float = 1.5
    w_mu: float = 1.0
    obstacle_sigma: float = 0.5      # decay length of the obstacle penalty [m]
    slope_max: float = 0.45          # tan(angle) above which a cell is untraversable
    max_step_up: float = 0.15        # largest height jump between neighbouring cells [m]


def build_cost_maps(terrain: Terrain, ds: int = 2, w: CostWeights | None = None,
                    robot_radius: float = ROBOT_RADIUS) -> dict:
    w = w or CostWeights()
    sl = (slice(None, None, ds), slice(None, None, ds))
    xs, ys = terrain.xs[::ds], terrain.ys[::ds]
    H = terrain.heights[sl]
    slope = terrain.maps["slope"][sl]
    dist = terrain.maps["dist"][sl]
    X, Y = np.meshgrid(xs, ys)
    mu = np.vectorize(lambda x, y: terrain.friction_at(x, y))(X, Y)
    blocked = (dist < robot_radius) | (slope > w.slope_max)
    pen = w.w_o * np.exp(-np.maximum(dist - robot_radius, 0.0) / w.obstacle_sigma)
    pen = np.where(dist > 5.0, 0.0, pen)
    return dict(H=H, slope=slope, dist=dist, mu=mu, blocked=blocked, pen=pen,
                xs=xs, ys=ys, res=terrain.res * ds, weights=w)
