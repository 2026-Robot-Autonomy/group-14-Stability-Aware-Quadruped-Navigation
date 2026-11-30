"""Arc-length path tracking: builds MPC references and converts world velocity to body commands."""
from __future__ import annotations

import numpy as np


class PathTracker:
    def __init__(self, path: np.ndarray, v_ref: float = 0.5, goal_tol: float = 0.25, slow_dist: float = 0.8):
        self.path = np.asarray(path, float)
        if len(self.path) < 2:
            self.path = np.vstack([self.path, self.path])
        seg = np.hypot(*np.diff(self.path, axis=0).T)
        self.cum = np.concatenate([[0.0], np.cumsum(seg)])
        self.total = float(self.cum[-1])
        self.v_ref, self.goal_tol, self.slow_dist = v_ref, goal_tol, slow_dist
        self.s_prog = 0.0

    def _project(self, p) -> float:
        a, b = self.path[:-1], self.path[1:]
        ab = b - a
        L2 = np.maximum((ab ** 2).sum(1), 1e-12)
        t = np.clip(((p - a) * ab).sum(1) / L2, 0, 1)
        proj = a + t[:, None] * ab
        i = int(np.argmin(((proj - p) ** 2).sum(1)))
        return float(self.cum[i] + t[i] * np.sqrt(L2[i]))

    def _at(self, s):
        s = np.clip(s, 0, self.total)
        return np.stack([np.interp(s, self.cum, self.path[:, 0]), np.interp(s, self.cum, self.path[:, 1])], 1)

    def cross_track(self, p) -> float:
        s = self._project(np.asarray(p))
        return float(np.linalg.norm(self._at(np.array([s]))[0] - p))

    def reached(self, p) -> bool:
        return bool(np.linalg.norm(np.asarray(p) - self.path[-1]) < self.goal_tol)

    def reference(self, p, N: int, dt: float):
        p = np.asarray(p, float)
        self.s_prog = max(self.s_prog, self._project(p))
        remaining = self.total - self.s_prog
        v = self.v_ref * min(1.0, max(remaining, 0.0) / self.slow_dist + 0.15)
        s = np.minimum(self.s_prog + v * dt * np.arange(1, N + 1), self.total)
        pos = self._at(s)
        ds = 0.05
        tang = self._at(np.minimum(s + ds, self.total)) - self._at(np.maximum(s - ds, 0))
        tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-9)
        vel = tang * v * (s < self.total - 1e-6)[:, None]
        return pos, vel


def velocity_to_body_command(
    u_w,
    yaw: float,
    k_yaw: float = 0.8,
    vx_lim=(-0.10, 0.35),
    vy_lim=0.10,
    wz_lim: float = 0.40
) -> np.ndarray:

    c, s = np.cos(yaw), np.sin(yaw)

    vx_b = c * u_w[0] + s * u_w[1]
    vy_b = -s * u_w[0] + c * u_w[1]

    e = 0.0

    if np.hypot(*u_w) > 0.05:
        e = (
            np.arctan2(u_w[1], u_w[0])
            - yaw + np.pi
        ) % (2 * np.pi) - np.pi

    wz = float(
        np.clip(k_yaw * e, -wz_lim, wz_lim)
    )

    scale = max(0.15, np.cos(e))

    return np.array([
        np.clip(vx_b * scale, *vx_lim),
        np.clip(vy_b * scale, -vy_lim, vy_lim),
        wz
    ])
