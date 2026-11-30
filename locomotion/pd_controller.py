"""Joint-space PD torque control: tau = Kp (q_d - q) + Kd (dq_d - dq) + tau_ff."""
from __future__ import annotations

import numpy as np

from config import TORQUE_LIMITS


class JointPD:
    def __init__(self, kp=(60.0, 60.0, 60.0), kd=(1.5, 1.5, 1.5), limits=TORQUE_LIMITS):
        self.kp = np.tile(np.asarray(kp, float), 4)
        self.kd = np.tile(np.asarray(kd, float), 4)
        self.limits = np.asarray(limits, float)

    def __call__(self, q, dq, q_des, dq_des=None, tau_ff=None) -> np.ndarray:
        dq_des = np.zeros_like(dq) if dq_des is None else dq_des
        tau = self.kp * (q_des - q) + self.kd * (dq_des - dq)
        if tau_ff is not None:
            tau = tau + tau_ff
        return np.clip(tau, -self.limits, self.limits)
