"""Direct MRAC for the body-velocity tracking channel.

Surrogate plant (per axis):  x' = a x + b u   (x = measured body velocity, u = velocity command given
to the gait; a, b unknown - they change with friction, payload, motor strength).
Reference model:             x_m' = a_m x_m + b_m r              (a_m < 0)
Control law:                 u = k_x x + k_r r
Error dynamics:              e = x - x_m,  e' = a_m e + b (k~_x x + k~_r r),  k~ = k - k*
Adaptation (Lyapunov):       k_x' = -g_x sgn(b) x e ,   k_r' = -g_r sgn(b) r e
V = e^2/2 + |b|/2 (k~_x^2/g_x + k~_r^2/g_r)  ->  V' = a_m e^2 <= 0.
Practical robustness: dead-zone on e, sigma-modification (leakage to the nominal gains), projection.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class MRACConfig:
    a_m: float = -3.0
    b_m: float = 3.0
    a_nom: float = -3.0
    b_nom: float = 3.0
    gamma_x: float = 1.0
    gamma_r: float = 2.0
    deadzone: float = 0.02
    sigma: float = 0.02
    kx_bounds: tuple = (-3.0, 1.0)
    kr_bounds: tuple = (0.4, 2.5)
    sign_b: float = 1.0


class ScalarMRAC:
    def __init__(self, cfg: MRACConfig | None = None, u_limits=(-1.0, 1.0)):
        self.cfg = cfg or MRACConfig()
        c = self.cfg
        self.kx0 = (c.a_m - c.a_nom) / c.b_nom
        self.kr0 = c.b_m / c.b_nom
        self.u_limits = u_limits
        self.reset()

    def reset(self, x0: float = 0.0) -> None:
        self.xm, self.kx, self.kr, self.e = x0, self.kx0, self.kr0, 0.0

    def step(self, r: float, x: float, dt: float) -> float:
        c = self.cfg
        self.xm += dt * (c.a_m * self.xm + c.b_m * r)
        e = x - self.xm
        self.e = e
        e_eff = 0.0 if abs(e) < c.deadzone else e - np.sign(e) * c.deadzone
        self.kx += dt * (-c.gamma_x * c.sign_b * x * e_eff - c.sigma * c.gamma_x * (self.kx - self.kx0))
        self.kr += dt * (-c.gamma_r * c.sign_b * r * e_eff - c.sigma * c.gamma_r * (self.kr - self.kr0))
        self.kx = float(np.clip(self.kx, *c.kx_bounds))
        self.kr = float(np.clip(self.kr, *c.kr_bounds))
        return float(np.clip(self.kx * x + self.kr * r, *self.u_limits))


class MRACVelocityController:
    """Three independent channels: vx, vy, wz."""

    def __init__(self, cfg: MRACConfig | None = None, limits=((-0.3, 0.9), (-0.45, 0.45), (-1.2, 1.2))):
        self.ch = [ScalarMRAC(cfg, lim) for lim in limits]

    def reset(self, x0=(0.0, 0.0, 0.0)) -> None:
        for c, x in zip(self.ch, x0):
            c.reset(x)

    def step(self, r, x, dt: float) -> np.ndarray:
        return np.array([c.step(float(ri), float(xi), dt) for c, ri, xi in zip(self.ch, r, x)])

    @property
    def xm(self) -> np.ndarray:
        return np.array([c.xm for c in self.ch])

    @property
    def gains(self) -> np.ndarray:
        return np.array([[c.kx, c.kr] for c in self.ch])
