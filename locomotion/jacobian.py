"""Analytic leg Jacobian  J = d p_foot / d q  (3x3, hip/base frame)."""
from __future__ import annotations

import numpy as np

from locomotion.forward_kinematics import LegGeometry


def leg_jacobian(g: LegGeometry, q) -> np.ndarray:
    q1, q2, q3 = q
    s23 = q2 + q3
    w = -g.l2 * np.cos(q2) - g.l3 * np.cos(s23)
    dpx2 = -g.l2 * np.cos(q2) - g.l3 * np.cos(s23)
    dpx3 = -g.l3 * np.cos(s23)
    dw2 = g.l2 * np.sin(q2) + g.l3 * np.sin(s23)
    dw3 = g.l3 * np.sin(s23)
    c1, s1 = np.cos(q1), np.sin(q1)
    py = c1 * g.y0 - s1 * w
    pz = s1 * g.y0 + c1 * w
    return np.array([[0.0, dpx2, dpx3],
                     [-pz, -s1 * dw2, -s1 * dw3],
                     [py, c1 * dw2, c1 * dw3]])


def damped_pinv(J: np.ndarray, lam: float = 0.02) -> np.ndarray:
    return J.T @ np.linalg.inv(J @ J.T + lam ** 2 * np.eye(J.shape[0]))
