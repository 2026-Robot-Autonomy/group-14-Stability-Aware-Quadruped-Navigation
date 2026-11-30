"""Metrics computed from NavigationStack / velocity-tracking logs."""
from __future__ import annotations

import numpy as np

from config import GRAVITY


def path_length(pos) -> float:
    return float(np.sum(np.hypot(*np.diff(pos[:, :2], axis=0).T))) if len(pos) > 1 else 0.0


def vel_rmse(vel_b, vel_des, skip: int = 25) -> float:
    e = vel_b[skip:] - vel_des[skip:]
    return float(np.sqrt(np.mean(np.sum(e[:, :2] ** 2, 1)))) if len(e) else float("nan")


def recovery_time(t, vel_b, vel_des, windows, thresh: float = 0.15, hold: float = 0.5, dt: float = 0.02) -> list[float]:
    """Time after each push ends until ||v - v_des|| < thresh continuously for `hold` seconds."""
    err = np.linalg.norm(vel_b[:, :2] - vel_des[:, :2], axis=1)
    k = max(1, int(hold / dt))
    out = []
    for _, t_end in windows:
        idx = np.flatnonzero(t >= t_end)
        rec = np.nan
        for i in idx:
            if i + k <= len(err) and np.all(err[i:i + k] < thresh):
                rec = t[i] - t_end
                break
        out.append(float(rec))
    return out


def compute_metrics(log: dict) -> dict:
    pos, t = log["pos"], log["t"]
    dist = path_length(pos)
    energy = float(np.sum(log["power"]) * log["dt"])
    stance = np.maximum(log["n_contact"], 1)
    rec = recovery_time(t, log["vel_b"], log["vel_des"], log["windows"], dt=log["dt"]) if len(log["windows"]) else []
    return dict(
        success=float(log["success"]), fell=float(log["fell"]), distance=dist, time=float(t[-1]) if len(t) else 0.0,
        vel_rmse=vel_rmse(log["vel_b"], log["vel_des"]), traj_rmse=float(np.sqrt(np.mean(log["cross_track"] ** 2))),
        slip=float(np.mean(log["slip"] / stance)), energy_J=energy,
        cot=energy / max(log["mass"] * GRAVITY * max(dist, 1e-3), 1e-6),
        min_obstacle_dist=float(np.min(log["obs_dist"])), collision=float(np.min(log["obs_dist"]) < 0.15),
        mpc_time_mean_ms=float(np.mean(log["mpc_times"]) * 1e3) if len(log["mpc_times"]) else float("nan"),
        mpc_time_max_ms=float(np.max(log["mpc_times"]) * 1e3) if len(log["mpc_times"]) else float("nan"),
        recovery_time=float(np.nanmean(rec)) if len(rec) and not np.all(np.isnan(rec)) else float("nan"),
        unrecovered_pushes=float(np.sum(np.isnan(rec))) if len(rec) else 0.0)
