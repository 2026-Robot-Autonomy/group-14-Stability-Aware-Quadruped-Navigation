"""Layer 1 - environment understanding helpers (local height samples, feature vectors)."""
from __future__ import annotations

import numpy as np

from simulation.terrain_generator import Terrain


def default_height_offsets(nx: int = 5, ny: int = 5, x_range=(-0.1, 0.5), y_range=(-0.2, 0.2)) -> np.ndarray:
    gx, gy = np.meshgrid(np.linspace(*x_range, nx), np.linspace(*y_range, ny))
    return np.stack([gx.ravel(), gy.ravel()], axis=1)           # (M,2) in the yaw frame


def local_height_samples(terrain: Terrain, pos_xy, yaw: float, offsets: np.ndarray) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, -s], [s, c]])
    pts = np.asarray(pos_xy)[None, :] + offsets @ R.T
    return terrain.height_at(pts[:, 0], pts[:, 1])


def terrain_feature_vector(terrain: Terrain, x: float, y: float) -> np.ndarray:
    """z = [h, slope, roughness, mu]."""
    return terrain.feature_vector(x, y)
