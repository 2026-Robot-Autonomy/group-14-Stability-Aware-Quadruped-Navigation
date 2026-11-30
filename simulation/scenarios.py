"""Environments A-D and the final challenge."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from adaptive_control.disturbance import DisturbanceSchedule, Push
from simulation.obstacle_generator import Obstacle, default_obstacle_course
from simulation.terrain_generator import (FrictionZone, Terrain, TerrainGenerator, _grid, _noise,
                                          stairs_profile, stones_profile)


@dataclass
class Scenario:
    name: str
    terrain: Terrain
    start: tuple          # (x, y, yaw)
    goal: tuple           # (x, y)
    disturbances: DisturbanceSchedule | None = None
    description: str = ""


def _gen():
    return TerrainGenerator(6.0, 3.0, 0.05)


def scenario_A(seed: int = 0) -> Scenario:
    return Scenario("A_flat", _gen().flat("A_flat"), (-5.0, 0.0, 0.0), (5.0, 0.0),
                    description="Flat terrain: locomotion training / benchmark")


def terrain_B(seed: int = 0) -> Terrain:
    rng = np.random.default_rng(seed)
    g = _gen()
    X, Y = _grid(g.rx, g.ry, g.res)
    H = np.zeros_like(X)
    rough = 0.035 * _noise(rng, X.shape, g.res, 0.12)
    H = np.where((X > -3.8) & (X < -2.2), rough, H)
    st = stones_profile(rng, X, Y, g.rx, g.ry, 0.25, 0.05)
    H = np.where((X >= -2.2) & (X < -0.4), st, H)
    H = np.where(X >= 0.2, stairs_profile(X, 0.04, 0.4, 3, 0.2, 0.8), H)
    return Terrain(H, g.rx, g.ry, g.res, name="B_uneven")


def scenario_B(seed: int = 0) -> Scenario:
    return Scenario("B_uneven", terrain_B(seed), (-5.0, 0.0, 0.0), (5.0, 0.0),
                    description="Rough patch -> stepping stones -> stairs up/down")


def scenario_C(seed: int = 0) -> Scenario:
    t = _gen().flat("C_obstacles", obstacles=default_obstacle_course())
    return Scenario("C_obstacles", t, (-5.0, 0.0, 0.0), (5.0, 0.0),
                    description="Obstacle course: straight line is blocked")


def scenario_D(seed: int = 0) -> Scenario:
    zones = [FrictionZone(-1.0, 1.5, -3.0, 3.0, 0.35)]
    pushes = [Push(4.0, 0.2, np.array([0.0, 25.0, 0.0])), Push(11.0, 0.2, np.array([-25.0, 0.0, 0.0]))]
    t = _gen().flat("D_disturbed", zones=zones)
    return Scenario("D_disturbed", t, (-5.0, 0.0, 0.0), (5.0, 0.0), DisturbanceSchedule(pushes, zones),
                    "Low-friction zone + lateral/backward pushes")


def scenario_challenge(seed: int = 0) -> Scenario:
    t = terrain_B(seed)
    t.obstacles = [Obstacle(3.9, 0.0, 0.25, 0.7), Obstacle(4.8, 1.2, 0.3, 0.6)]
    t.name = "final_challenge"
    zones = [FrictionZone(-1.0, 0.0, -3.0, 3.0, 0.5)]
    t.friction_zones = zones
    ds = DisturbanceSchedule([Push(6.0, 0.2, np.array([0.0, -25.0, 0.0]))], zones)
    return Scenario("challenge", t, (-5.0, 0.0, 0.0), (5.3, -0.6), ds, "Final integrated mission")


def scenario_demo(seed: int = 0) -> Scenario:
    base = scenario_challenge(seed)
    t = base.terrain
    obstacles = [Obstacle(-3.0, -0.65, 0.25, 0.80),
                 Obstacle(0.0, 0.85, 0.30, 0.95),
                 Obstacle(3.3, -0.85, 0.30, 0.95)]
    terrain = Terrain(t.heights, t.rx, t.ry, t.res, obstacles,
                      t.friction_zones, name="demo_course")
    return Scenario("demo", terrain, base.start, base.goal,
                    base.disturbances, "Staggered obstacle demonstration")

SCENARIOS = {"A": scenario_A, "B": scenario_B, "C": scenario_C, "D": scenario_D, "challenge": scenario_challenge}
