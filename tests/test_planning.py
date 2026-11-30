import numpy as np
from planning.dynamic_programming import DPPlanner
from simulation.obstacle_generator import Obstacle
from simulation.terrain_generator import TerrainGenerator


def test_dp_avoids_obstacle():
    gen = TerrainGenerator(4.0, 3.0, 0.05)
    t = gen.flat(obstacles=[Obstacle(0.0, 0.0, 0.3, 0.8)])
    path = DPPlanner(t).plan((-3.0, 0.0), (3.0, 0.0))
    assert np.allclose(path[0], (-3, 0)) and np.allclose(path[-1], (3, 0))
    assert t.map_at("dist", path[:, 0], path[:, 1]).min() > 0.25


def test_dp_straight_on_flat():
    t = TerrainGenerator(4.0, 3.0, 0.05).flat()
    path = DPPlanner(t).plan((-3.0, 0.0), (3.0, 0.0))
    assert np.abs(path[:, 1]).max() < 0.15


def test_terrain_height_interpolation():
    gen = TerrainGenerator(4.0, 2.0, 0.05)       # spawn disk (r<1.4 m) is flattened, so start stairs at x=1.6
    t = gen.stairs(0.04, 0.4, 3, 1.6)
    assert abs(float(t.height_at(1.8, 0.0)) - 0.04) < 0.005
    assert abs(float(t.height_at(2.6, 0.0)) - 0.12) < 0.005
