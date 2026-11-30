"""Receding-horizon QP MPC (cvxpy/OSQP) with linearised obstacle half-space constraints.

min  sum_k  q_p |p_k - p_ref_k|^2 + q_v |v_k - v_ref_k|^2 + r_u |u_k|^2 + s |u_k - u_{k-1}|^2 + w * slack
s.t. dynamics, |u|_inf <= v_max, |du|_inf <= du_max,
     n_k . p_k + slack >= n_k . c + r_c + r_robot + margin   for the M nearest obstacle discs.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import cvxpy as cp
import numpy as np

from predictive_control.robot_model import BodyMotionModel


@dataclass
class MPCConfig:
    N: int = 15
    dt: float = 0.1
    tau_v: float = 0.35
    v_max: float = 0.6
    du_max: float = 0.15            # max change of commanded velocity per MPC step [m/s]
    q_pos: float = 10.0
    q_vel: float = 1.0
    r_u: float = 0.05
    s_du: float = 0.5
    robot_radius: float = 0.30
    margin: float = 0.10
    n_obs: int = 4
    influence: float = 1.2
    slack_w: float = 1e4


class MPCController:
    def __init__(self, cfg: MPCConfig | None = None):
        self.cfg = cfg or MPCConfig()
        self.model = BodyMotionModel(self.cfg.dt, self.cfg.tau_v)
        self._pred = None
        self._u_prev = np.zeros(2)
        self.last_solve_time = 0.0
        self._build()

    def _build(self) -> None:
        c, N, M = self.cfg, self.cfg.N, self.cfg.n_obs
        a = self.model.alpha
        self.x0 = cp.Parameter(4)
        self.pref = cp.Parameter((N, 2))
        self.vref = cp.Parameter((N, 2))
        self.u_prev = cp.Parameter(2)
        self.NX, self.NY, self.RHS = cp.Parameter((N, M)), cp.Parameter((N, M)), cp.Parameter((N, M))
        px, py = cp.Variable(N + 1), cp.Variable(N + 1)
        vx, vy = cp.Variable(N + 1), cp.Variable(N + 1)
        ux, uy = cp.Variable(N), cp.Variable(N)
        slack = cp.Variable((N, M), nonneg=True)
        self.vars = dict(px=px, py=py, vx=vx, vy=vy, ux=ux, uy=uy)
        cons = [px[0] == self.x0[0], py[0] == self.x0[1], vx[0] == self.x0[2], vy[0] == self.x0[3],
                px[1:] == px[:-1] + c.dt * vx[:-1], py[1:] == py[:-1] + c.dt * vy[:-1],
                vx[1:] == vx[:-1] + a * (ux - vx[:-1]), vy[1:] == vy[:-1] + a * (uy - vy[:-1]),
                ux <= c.v_max, ux >= -c.v_max, uy <= c.v_max, uy >= -c.v_max,
                ux[0] - self.u_prev[0] <= c.du_max, ux[0] - self.u_prev[0] >= -c.du_max,
                uy[0] - self.u_prev[1] <= c.du_max, uy[0] - self.u_prev[1] >= -c.du_max,
                ux[1:] - ux[:-1] <= c.du_max, ux[1:] - ux[:-1] >= -c.du_max,
                uy[1:] - uy[:-1] <= c.du_max, uy[1:] - uy[:-1] >= -c.du_max]
        for m in range(M):
            cons.append(cp.multiply(self.NX[:, m], px[1:]) + cp.multiply(self.NY[:, m], py[1:])
                        + slack[:, m] >= self.RHS[:, m])
        cost = (c.q_pos * (cp.sum_squares(px[1:] - self.pref[:, 0]) + cp.sum_squares(py[1:] - self.pref[:, 1]))
                + c.q_vel * (cp.sum_squares(vx[1:] - self.vref[:, 0]) + cp.sum_squares(vy[1:] - self.vref[:, 1]))
                + c.r_u * (cp.sum_squares(ux) + cp.sum_squares(uy))
                + c.s_du * (cp.sum_squares(cp.diff(ux)) + cp.sum_squares(cp.diff(uy)))
                + c.slack_w * cp.sum(slack))
        self.prob = cp.Problem(cp.Minimize(cost), cons)

    def _obstacle_params(self, pts: np.ndarray, circles):
        c, N, M = self.cfg, self.cfg.N, self.cfg.n_obs
        NX, NY, RHS = np.zeros((N, M)), np.zeros((N, M)), np.full((N, M), -1e3)
        if circles is None or len(circles) == 0:
            return NX, NY, RHS
        circles = np.asarray(circles, float)
        for k in range(N):
            d = np.hypot(pts[k, 0] - circles[:, 0], pts[k, 1] - circles[:, 1]) - circles[:, 2]
            for j, idx in enumerate(np.argsort(d)[:M]):
                if d[idx] > c.influence:
                    continue
                vec = pts[k] - circles[idx, :2]
                nrm = np.linalg.norm(vec)
                n = vec / nrm if nrm > 1e-6 else np.array([1.0, 0.0])
                NX[k, j], NY[k, j] = n
                RHS[k, j] = n @ circles[idx, :2] + circles[idx, 2] + c.robot_radius + c.margin
        return NX, NY, RHS

    def reset(self) -> None:
        self._pred, self._u_prev = None, np.zeros(2)

    def solve(self, x0, pref, vref, circles=None):
        c, N = self.cfg, self.cfg.N
        pref = np.asarray(pref, float).reshape(N, 2)
        vref = np.asarray(vref, float).reshape(N, 2)
        lin = pref if self._pred is None else np.vstack([self._pred[1:], self._pred[-1:]])
        NX, NY, RHS = self._obstacle_params(lin, circles)
        self.x0.value = np.asarray(x0, float)
        self.pref.value, self.vref.value, self.u_prev.value = pref, vref, self._u_prev
        self.NX.value, self.NY.value, self.RHS.value = NX, NY, RHS
        t0 = time.perf_counter()
        try:
            self.prob.solve(solver=cp.OSQP, warm_start=True, eps_abs=1e-4, eps_rel=1e-4, max_iter=8000)
            status = self.prob.status
        except cp.error.SolverError:
            status = "solver_error"
        self.last_solve_time = time.perf_counter() - t0
        v = self.vars
        if status in ("optimal", "optimal_inaccurate") and v["ux"].value is not None:
            u = np.array([v["ux"].value[0], v["uy"].value[0]])
            self._pred = np.stack([v["px"].value[1:], v["py"].value[1:]], axis=1)
        else:
            u = np.clip(vref[0], -c.v_max, c.v_max)
            self._pred = None
        self._u_prev = u.copy()
        return u, dict(status=status, time=self.last_solve_time, pred=self._pred)
