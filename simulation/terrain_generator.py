"""2.5D terrain (height map + obstacles + friction zones) and procedural generators.

Grid convention (identical to MuJoCo hfield): heights[iy, ix], x_j = -rx + j*res, y_i = -ry + i*res.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy import ndimage

from config import HFIELD_ZMAX
from simulation.obstacle_generator import Obstacle


@dataclass(frozen=True)
class FrictionZone:
    xmin: float
    xmax: float
    ymin: float
    ymax: float
    mu: float

    def contains(self, x: float, y: float) -> bool:
        return self.xmin <= x <= self.xmax and self.ymin <= y <= self.ymax


class Terrain:
    def __init__(self, heights, rx, ry, res, obstacles: Sequence[Obstacle] = (),
                 friction_zones: Sequence[FrictionZone] = (), name: str = "terrain"):
        self.rx, self.ry, self.res = float(rx), float(ry), float(res)
        self.nx = int(round(2 * self.rx / self.res)) + 1
        self.ny = int(round(2 * self.ry / self.res)) + 1
        heights = np.asarray(heights, float)
        if heights.shape != (self.ny, self.nx):
            raise ValueError(f"heights shape {heights.shape} != {(self.ny, self.nx)}")
        self.heights = np.clip(heights, 0.0, HFIELD_ZMAX)
        self.obstacles = list(obstacles)
        self.friction_zones = list(friction_zones)
        self.name = name
        self._maps = None

    # ------------------------------------------------------------------ geometry
    @property
    def xs(self) -> np.ndarray:
        return -self.rx + self.res * np.arange(self.nx)

    @property
    def ys(self) -> np.ndarray:
        return -self.ry + self.res * np.arange(self.ny)

    def set_heights(self, heights) -> None:
        self.heights = np.clip(np.asarray(heights, float), 0.0, HFIELD_ZMAX)
        self._maps = None

    def height_at(self, x, y):
        """Bilinear interpolation, clamped at the border. Works on scalars or arrays."""
        x, y = np.asarray(x, float), np.asarray(y, float)
        fx = np.clip((x + self.rx) / self.res, 0.0, self.nx - 1 - 1e-9)
        fy = np.clip((y + self.ry) / self.res, 0.0, self.ny - 1 - 1e-9)
        ix, iy = np.floor(fx).astype(int), np.floor(fy).astype(int)
        tx, ty = fx - ix, fy - iy
        H = self.heights
        h0 = H[iy, ix] * (1 - tx) + H[iy, ix + 1] * tx
        h1 = H[iy + 1, ix] * (1 - tx) + H[iy + 1, ix + 1] * tx
        return h0 * (1 - ty) + h1 * ty

    def cell(self, x, y):
        ix = np.clip(np.rint((np.asarray(x, float) + self.rx) / self.res).astype(int), 0, self.nx - 1)
        iy = np.clip(np.rint((np.asarray(y, float) + self.ry) / self.res).astype(int), 0, self.ny - 1)
        return iy, ix

    def in_bounds(self, x: float, y: float, margin: float = 0.0) -> bool:
        return abs(x) <= self.rx - margin and abs(y) <= self.ry - margin

    # ------------------------------------------------------------------ derived maps
    @property
    def maps(self) -> dict:
        if self._maps is None:
            H = self.heights
            gy, gx = np.gradient(H, self.res)
            slope = np.hypot(gx, gy)                               # tan(angle)
            edge = ndimage.maximum_filter(H, size=3) - ndimage.minimum_filter(H, size=3)
            m1 = ndimage.uniform_filter(H, 5)
            m2 = ndimage.uniform_filter(H * H, 5)
            rough = np.sqrt(np.maximum(m2 - m1 * m1, 0.0))
            X, Y = np.meshgrid(self.xs, self.ys)
            occ = np.zeros_like(H, bool)
            for ob in self.obstacles:
                occ |= (np.abs(X - ob.cx) <= ob.hx) & (np.abs(Y - ob.cy) <= ob.hy)
            dist = ndimage.distance_transform_edt(~occ) * self.res if occ.any() else np.full_like(H, 10.0)
            self._maps = dict(slope=slope, edge=edge, rough=rough, occ=occ, dist=dist)
        return self._maps

    def map_at(self, name: str, x, y):
        iy, ix = self.cell(x, y)
        return self.maps[name][iy, ix]

    def friction_at(self, x: float, y: float, default: float = 1.0) -> float:
        for z in self.friction_zones:
            if z.contains(x, y):
                return z.mu
        return default

    def feature_vector(self, x: float, y: float) -> np.ndarray:
        """z = [h, |grad h|, roughness, mu]  (Layer-1 terrain feature)."""
        return np.array([float(self.height_at(x, y)), float(self.map_at("slope", x, y)),
                         float(self.map_at("rough", x, y)), self.friction_at(x, y)])


# ---------------------------------------------------------------------- generators
def _grid(rx, ry, res):
    nx, ny = int(round(2 * rx / res)) + 1, int(round(2 * ry / res)) + 1
    return np.meshgrid(-rx + res * np.arange(nx), -ry + res * np.arange(ny))


def _flatten(H, X, Y, center=(0.0, 0.0), radius=0.8, blend=0.6):
    r = np.hypot(X - center[0], Y - center[1])
    w = np.clip((r - radius) / blend, 0, 1)
    return H * (w * w * (3 - 2 * w))


def _noise(rng, shape, res, cell, smooth=1.0):
    """Smooth noise in [0,1]."""
    ny, nx = shape
    block = max(1, int(round(cell / res)))
    coarse = rng.uniform(0, 1, (int(np.ceil(ny / block)), int(np.ceil(nx / block))))
    n = np.kron(coarse, np.ones((block, block)))[:ny, :nx]
    return ndimage.gaussian_filter(n, smooth)


def stairs_profile(X, step_h=0.04, step_w=0.35, n_steps=3, x0=0.0, plateau=0.8):
    u = (X - x0) / step_w
    up = np.clip(np.floor(u) + 1, 0, n_steps)
    pe = n_steps + plateau / step_w
    down = np.clip(np.floor(u - pe) + 1, 0, n_steps)
    return (up - down) * step_h


def stones_profile(rng, X, Y, rx, ry, tile=0.25, h_max=0.06):
    tx = np.floor((X + rx) / tile).astype(int)
    ty = np.floor((Y + ry) / tile).astype(int)
    table = rng.uniform(0, h_max, (ty.max() + 1, tx.max() + 1))
    return table[ty, tx]


class TerrainGenerator:
    def __init__(self, rx: float = 6.0, ry: float = 3.0, res: float = 0.05):
        self.rx, self.ry, self.res = rx, ry, res

    def _make(self, H, X, Y, name, flatten=True, obstacles=(), zones=()):
        if flatten:
            H = _flatten(H, X, Y)
        return Terrain(H, self.rx, self.ry, self.res, obstacles, zones, name)

    def flat(self, name="flat", obstacles=(), zones=()):
        X, Y = _grid(self.rx, self.ry, self.res)
        return self._make(np.zeros_like(X), X, Y, name, False, obstacles, zones)

    def rough(self, rng, amp=0.03, cell=0.12):
        X, Y = _grid(self.rx, self.ry, self.res)
        return self._make(amp * _noise(rng, X.shape, self.res, cell), X, Y, "rough")

    def slope(self, angle=0.15, period=4.0, hmax=0.25):
        X, Y = _grid(self.rx, self.ry, self.res)
        tri = np.abs(((X / period) % 1.0) * 2 - 1)               # triangle wave in [0,1]
        H = np.minimum((1 - tri) * period / 2 * np.tan(angle), hmax)
        return self._make(H, X, Y, "slope")

    def stairs(self, step_h=0.04, step_w=0.35, n_steps=3, x0=0.5):
        X, Y = _grid(self.rx, self.ry, self.res)
        return self._make(stairs_profile(X, step_h, step_w, n_steps, x0), X, Y, "stairs")

    def stones(self, rng, tile=0.25, h_max=0.06):
        X, Y = _grid(self.rx, self.ry, self.res)
        return self._make(stones_profile(rng, X, Y, self.rx, self.ry, tile, h_max), X, Y, "stones")

    def random_training(self, rng: np.random.Generator, difficulty: float = 0.5) -> Terrain:
        d = float(np.clip(difficulty, 0, 1))
        kind = rng.choice(["flat", "rough", "slope", "stairs", "stones"], p=[0.2, 0.3, 0.2, 0.15, 0.15])
        if kind == "flat":
            return self.flat()
        if kind == "rough":
            return self.rough(rng, amp=0.01 + 0.05 * d)
        if kind == "slope":
            return self.slope(angle=0.05 + 0.2 * d, period=rng.uniform(3, 5))
        if kind == "stairs":
            return self.stairs(step_h=0.02 + 0.05 * d, step_w=rng.uniform(0.3, 0.45), x0=rng.uniform(0.8, 1.5))
        return self.stones(rng, tile=rng.uniform(0.2, 0.35), h_max=0.02 + 0.06 * d)
