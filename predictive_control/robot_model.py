"""Simplified body-motion model used by the MPC:  x = [px, py, vx, vy], u = commanded velocity.
p+ = p + dt v ;  v+ = v + alpha (u - v),  alpha = 1 - exp(-dt/tau)   (first-order velocity lag of the gait)."""
from __future__ import annotations

import numpy as np


class BodyMotionModel:
    def __init__(self, dt: float = 0.1, tau: float = 0.35):
        self.dt, self.tau = dt, tau
        a = 1.0 - np.exp(-dt / tau)
        self.alpha = a
        self.A = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1 - a, 0], [0, 0, 0, 1 - a]], float)
        self.B = np.array([[0, 0], [0, 0], [a, 0], [0, a]], float)

    def step(self, x, u):
        return self.A @ np.asarray(x) + self.B @ np.asarray(u)
