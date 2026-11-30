"""Whole-body execution: gait -> IK -> PD (+ Jacobian-transpose gravity feed-forward)."""
from __future__ import annotations

import numpy as np

from config import GRAVITY, TORQUE_LIMITS
from locomotion.jacobian import damped_pinv
from locomotion.kinematics import QuadKinematics
from locomotion.pd_controller import JointPD
from locomotion.trot_gait import GaitParams, TrotGait


class LocomotionController:
    def __init__(self, kin: QuadKinematics, mass: float, params: GaitParams | None = None,
                 pd: JointPD | None = None, ctx=None, ff_scale: float = 1.0):
        self.kin = kin
        self.mass = mass
        self.ctx = ctx
        self.ff_scale = ff_scale
        self.pd = pd or JointPD()
        self.gait = TrotGait(kin.nominal_xy, kin.hip_xy, params)
        self.q_des = np.zeros(12)
        self.dq_des = np.zeros(12)
        self.tau_ff = np.zeros(12)
        self.stance = np.ones(4, bool)

    def reset(self, state=None) -> None:
        self.gait.reset()
        feet = self.gait.p.copy()
        self.q_des = self.kin.inverse(feet)
        self.dq_des[:] = 0.0
        self.tau_ff[:] = 0.0

    def set_gait_params(self, freq=None, step_height=None, body_height=None) -> None:
        p = self.gait.params
        if freq is not None:
            p.freq = float(np.clip(freq, 1.2, 3.5))
        if step_height is not None:
            p.step_height = float(np.clip(step_height, 0.03, 0.14))
        if body_height is not None:
            p.body_height = float(np.clip(body_height, 0.20, 0.32))

    def update(self, state, cmd, dt: float) -> None:
        feet, stance, vel = self.gait.update(dt, cmd, state, self.ctx)
        self.q_des = self.kin.inverse(feet)
        J = self.kin.foot_jacobians(state.q)
        self.dq_des = np.clip(np.concatenate([damped_pinv(J[i]) @ vel[i] for i in range(4)]), -15, 15)
        self.tau_ff[:] = 0.0
        n = int(stance.sum())
        if n > 0 and self.ff_scale > 0:
            F = np.array([0.0, 0.0, self.mass * GRAVITY / n])    # ground reaction on a stance foot
            for i in np.flatnonzero(stance):
                self.tau_ff[3 * i:3 * i + 3] = -self.ff_scale * J[i].T @ F
        self.stance = stance

    def torques(self, q, dq) -> np.ndarray:
        return self.pd(q, dq, self.q_des, self.dq_des, self.tau_ff)
