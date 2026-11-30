"""Plain data container returned by Go1Sim.get_state()."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class RobotState:
    t: float
    pos: np.ndarray            # (3,) base position, world
    R: np.ndarray              # (3,3) body -> world rotation
    rpy: np.ndarray            # (3,) roll, pitch, yaw
    lin_vel_w: np.ndarray      # (3,)
    lin_vel_b: np.ndarray      # (3,)
    ang_vel_b: np.ndarray      # (3,)
    q: np.ndarray              # (12,) joint positions (FR,FL,RR,RL x hip,thigh,calf)
    dq: np.ndarray             # (12,)
    foot_pos_w: np.ndarray     # (4,3)
    foot_pos_b: np.ndarray     # (4,3)
    foot_vel_w: np.ndarray     # (4,3)
    foot_contact: np.ndarray   # (4,) bool
    foot_force: np.ndarray     # (4,) normal force [N]
    trunk_contact: bool

    @property
    def yaw(self) -> float:
        return float(self.rpy[2])

    @property
    def gravity_body(self) -> np.ndarray:
        return self.R.T @ np.array([0.0, 0.0, -1.0])
