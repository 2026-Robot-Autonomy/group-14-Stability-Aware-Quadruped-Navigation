"""Four-leg wrapper around the analytic FK / IK / Jacobian."""
from __future__ import annotations

import numpy as np

from config import LEG_NAMES
from locomotion.forward_kinematics import LegGeometry, leg_fk_base
from locomotion.inverse_kinematics import leg_ik_base
from locomotion.jacobian import leg_jacobian


class QuadKinematics:
    def __init__(self, legs: list[LegGeometry]):
        self.legs = legs
        self.hip_xy = np.array([g.hip_offset[:2] for g in legs])
        self.nominal_xy = np.array([[g.hip_offset[0], g.hip_offset[1] + g.y0] for g in legs])

    @classmethod
    def default(cls) -> "QuadKinematics":
        return cls([LegGeometry.default(l) for l in LEG_NAMES])

    @classmethod
    def from_model(cls, model) -> "QuadKinematics":
        return cls([LegGeometry.from_model(model, l) for l in LEG_NAMES])

    def foot_positions(self, q12) -> np.ndarray:
        q = np.asarray(q12).reshape(4, 3)
        return np.array([leg_fk_base(g, q[i]) for i, g in enumerate(self.legs)])

    def foot_jacobians(self, q12) -> np.ndarray:
        q = np.asarray(q12).reshape(4, 3)
        return np.array([leg_jacobian(g, q[i]) for i, g in enumerate(self.legs)])

    def inverse(self, feet_b) -> np.ndarray:
        feet_b = np.asarray(feet_b).reshape(4, 3)
        return np.concatenate([leg_ik_base(g, feet_b[i]) for i, g in enumerate(self.legs)])
