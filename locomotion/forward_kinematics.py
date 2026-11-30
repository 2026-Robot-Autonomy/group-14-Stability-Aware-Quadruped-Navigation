"""Leg forward kinematics (hip frame, base frame).

Joint chain (Go1): q1 hip abduction about x, q2 thigh about y, q3 calf about y.
Planar leg (after abduction):  px = -l2 sin q2 - l3 sin(q2+q3),  w = -l2 cos q2 - l3 cos(q2+q3)
Foot in hip frame:             p = Rx(q1) [px, y0, w]^T,  y0 = signed lateral thigh offset.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from config import (ABAD_Y0, CALF_LENGTH, HIP_OFFSETS, JOINT_LIMITS, THIGH_LENGTH)


@dataclass(frozen=True)
class LegGeometry:
    name: str
    hip_offset: np.ndarray       # hip joint position in base frame (3,)
    y0: float
    l2: float
    l3: float
    q_min: np.ndarray
    q_max: np.ndarray

    @classmethod
    def default(cls, leg: str) -> "LegGeometry":
        return cls(leg, np.array(HIP_OFFSETS[leg], float), ABAD_Y0[leg], THIGH_LENGTH, CALF_LENGTH,
                   JOINT_LIMITS[:, 0].copy(), JOINT_LIMITS[:, 1].copy())

    @classmethod
    def from_model(cls, model, leg: str) -> "LegGeometry":
        """Read the true geometry from the MJCF so FK matches the simulator exactly."""
        import mujoco
        from simulation.contact_sensor import find_foot_geom

        def bid(n):
            i = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n)
            if i < 0:
                raise RuntimeError(f"body {n} not found")
            return i

        hip = model.body_pos[bid(f"{leg}_hip")].copy()
        thigh = model.body_pos[bid(f"{leg}_thigh")]
        calf = model.body_pos[bid(f"{leg}_calf")]
        foot = model.geom_pos[find_foot_geom(model, leg)]
        lims = []
        for s in ("hip_joint", "thigh_joint", "calf_joint"):
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{leg}_{s}")
            lims.append(model.jnt_range[jid].copy())
        lims = np.array(lims)
        return cls(leg, hip, float(thigh[1]), float(-calf[2]), float(-foot[2]), lims[:, 0], lims[:, 1])


def leg_fk_hip(g: LegGeometry, q) -> np.ndarray:
    q1, q2, q3 = q
    s23 = q2 + q3
    px = -g.l2 * np.sin(q2) - g.l3 * np.sin(s23)
    w = -g.l2 * np.cos(q2) - g.l3 * np.cos(s23)
    c1, s1 = np.cos(q1), np.sin(q1)
    return np.array([px, c1 * g.y0 - s1 * w, s1 * g.y0 + c1 * w])


def leg_fk_base(g: LegGeometry, q) -> np.ndarray:
    return g.hip_offset + leg_fk_hip(g, q)
