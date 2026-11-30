"""Local foothold selection  J_foot = w1 E_height + w2 E_slope + w3 E_collision + w4 E_reach
and the TerrainContext object consumed by the gait generator."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from simulation.terrain_generator import Terrain


@dataclass
class FootholdWeights:
    w_height: float = 1.0
    w_slope: float = 1.0
    w_collision: float = 3.0
    w_reach: float = 0.5


class FootholdPlanner:
    def __init__(self, terrain: Terrain, weights: FootholdWeights | None = None, spacing: float = 0.03,
                 n_side: int = 2, reach_max: float = 0.28, slope_max: float = 0.5, edge_max: float = 0.05,
                 foot_radius: float = 0.03, clearance: float = 0.06, step_scale: float = 0.1):
        self.terrain = terrain
        self.w = weights or FootholdWeights()
        self.spacing, self.n_side = spacing, n_side
        self.reach_max, self.slope_max, self.edge_max = reach_max, slope_max, edge_max
        self.foot_radius, self.clearance, self.step_scale = foot_radius, clearance, step_scale
        off = np.arange(-n_side, n_side + 1) * spacing
        gx, gy = np.meshgrid(off, off)
        self.offsets = np.stack([gx.ravel(), gy.ravel()], axis=1)

    def set_terrain(self, terrain: Terrain) -> None:
        self.terrain = terrain

    def costs(self, nominal_w, hip_w):
        t = self.terrain
        c = np.asarray(nominal_w)[None, :] + self.offsets
        h = t.height_at(c[:, 0], c[:, 1])
        h_nom = float(t.height_at(nominal_w[0], nominal_w[1]))
        slope = t.map_at("slope", c[:, 0], c[:, 1])
        edge = t.map_at("edge", c[:, 0], c[:, 1])
        dist = t.map_at("dist", c[:, 0], c[:, 1])
        reach = np.linalg.norm(c - np.asarray(hip_w)[None, :], axis=1)
        e_h = np.abs(h - h_nom) / self.step_scale
        e_s = slope / self.slope_max + edge / self.edge_max
        e_c = np.clip((self.clearance - dist) / self.clearance, 0, 1)
        e_r = np.linalg.norm(self.offsets, axis=1) / (self.spacing * self.n_side * np.sqrt(2))
        J = self.w.w_height * e_h + self.w.w_slope * e_s + self.w.w_collision * e_c + self.w.w_reach * e_r
        feasible = (dist > self.foot_radius) & (reach <= self.reach_max) & (slope <= 1.5 * self.slope_max) \
            & (edge <= 2 * self.edge_max)
        return c, h, J, feasible

    def select(self, nominal_w, hip_w):
        c, h, J, ok = self.costs(np.asarray(nominal_w, float), np.asarray(hip_w, float))
        J = np.where(ok, J, np.inf)
        k = int(np.argmin(J)) if np.isfinite(J).any() else int(np.argmin(np.linalg.norm(self.offsets, axis=1)))
        return c[k], float(h[k])


class TerrainContext:
    """mode: 'none' (flat assumption) | 'height' (adapt foot height) | 'foothold' (height + selection)."""

    def __init__(self, terrain: Terrain, mode: str = "height", planner: FootholdPlanner | None = None):
        assert mode in ("none", "height", "foothold")
        self.terrain, self.mode = terrain, mode
        self.planner = planner or (FootholdPlanner(terrain) if mode == "foothold" else None)

    def set_terrain(self, terrain: Terrain) -> None:
        self.terrain = terrain
        if self.planner is not None:
            self.planner.set_terrain(terrain)

    def height(self, xy) -> np.ndarray:
        xy = np.asarray(xy, float).reshape(-1, 2)
        return np.atleast_1d(self.terrain.height_at(xy[:, 0], xy[:, 1]))

    def touchdown(self, leg: int, xy_w, hip_xy_w):
        if self.mode == "foothold" and self.planner is not None:
            return self.planner.select(xy_w, hip_xy_w)
        return np.asarray(xy_w), float(self.height(xy_w)[0])
