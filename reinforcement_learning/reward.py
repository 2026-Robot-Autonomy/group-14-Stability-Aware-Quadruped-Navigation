"""Reward shaping for velocity-tracking locomotion."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class RewardWeights:
    track_lin: float = 1.0
    track_ang: float = 0.5
    sigma: float = 0.25
    lin_vel_z: float = -2.0
    ang_vel_xy: float = -0.05
    orientation: float = -2.0
    torque: float = -1e-5
    action_rate: float = -0.05
    height: float = -5.0
    slip: float = -0.2
    alive: float = 0.2
    termination: float = -5.0


def compute_reward(w: RewardWeights, state, cmd, tau_sq: float, action, prev_action, height_err: float,
                   slip: float, terminated: bool):
    lin_err = np.sum((cmd[:2] - state.lin_vel_b[:2]) ** 2)
    ang_err = (cmd[2] - state.ang_vel_b[2]) ** 2
    terms = dict(
        track_lin=w.track_lin * np.exp(-lin_err / w.sigma),
        track_ang=w.track_ang * np.exp(-ang_err / w.sigma),
        lin_vel_z=w.lin_vel_z * state.lin_vel_b[2] ** 2,
        ang_vel_xy=w.ang_vel_xy * np.sum(state.ang_vel_b[:2] ** 2),
        orientation=w.orientation * np.sum(state.rpy[:2] ** 2),
        torque=w.torque * tau_sq,
        action_rate=w.action_rate * np.sum((np.asarray(action) - np.asarray(prev_action)) ** 2),
        height=w.height * height_err ** 2,
        slip=w.slip * slip,
        alive=w.alive,
        termination=w.termination if terminated else 0.0,
    )
    return float(sum(terms.values())), terms
