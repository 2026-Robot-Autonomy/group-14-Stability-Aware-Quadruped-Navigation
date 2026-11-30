"""Closed-form leg inverse kinematics (knee-backward solution)."""
from __future__ import annotations

import numpy as np

from locomotion.forward_kinematics import LegGeometry


def _wrap(a: float) -> float:
    return (a + np.pi) % (2 * np.pi) - np.pi


def leg_ik_hip(g: LegGeometry, p, clip: bool = True) -> np.ndarray:
    px, py, pz = p
    r2 = max(py * py + pz * pz, g.y0 ** 2 + 1e-6)
    w = -np.sqrt(r2 - g.y0 ** 2)
    q1 = _wrap(np.arctan2(pz, py) - np.arctan2(w, g.y0))
    L2 = px * px + w * w
    L = float(np.clip(np.sqrt(L2), abs(g.l2 - g.l3) + 1e-3, g.l2 + g.l3 - 1e-3))
    sc = L / np.sqrt(L2) if L2 > 1e-12 else 1.0
    cos_q3 = (L * L - g.l2 ** 2 - g.l3 ** 2) / (2 * g.l2 * g.l3)
    q3 = -np.arccos(np.clip(cos_q3, -1.0, 1.0))
    A = g.l2 + g.l3 * np.cos(q3)
    B = g.l3 * np.sin(q3)
    q2 = _wrap(np.arctan2(-px * sc, -w * sc) - np.arctan2(B, A))
    q = np.array([q1, q2, q3])
    return np.clip(q, g.q_min, g.q_max) if clip else q


def leg_ik_base(g: LegGeometry, p_base, clip: bool = True) -> np.ndarray:
    return leg_ik_hip(g, np.asarray(p_base, float) - g.hip_offset, clip)
