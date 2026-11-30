"""Lyapunov analysis tools for the MRAC law and a surrogate-plant simulator for verifying V' <= 0."""
from __future__ import annotations

import numpy as np
from scipy import linalg

from adaptive_control.mrac import MRACConfig, ScalarMRAC


def ideal_gains(a: float, b: float, a_m: float, b_m: float):
    """Matching conditions: k_x* = (a_m - a)/b,  k_r* = b_m/b."""
    return (a_m - a) / b, b_m / b


def mrac_lyapunov(e: float, kx: float, kr: float, kx_star: float, kr_star: float, b: float,
                  gx: float, gr: float) -> float:
    return 0.5 * e * e + 0.5 * abs(b) * ((kx - kx_star) ** 2 / gx + (kr - kr_star) ** 2 / gr)


def solve_lyapunov(A: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """P solving A^T P + P A = -Q (A Hurwitz, Q > 0) for the MIMO case."""
    P = linalg.solve_continuous_lyapunov(A.T, -Q)
    if np.min(np.linalg.eigvalsh(0.5 * (P + P.T))) <= 0:
        raise ValueError("P is not positive definite: A is not Hurwitz")
    return P


def simulate_surrogate(a: float, b: float, ref_fn, T: float = 20.0, dt: float = 0.005,
                       cfg: MRACConfig | None = None, adapt: bool = True):
    """Run MRAC on the true first-order plant x' = a x + b u. Returns dict of time histories incl. V(t)."""
    cfg = cfg or MRACConfig(deadzone=0.0, sigma=0.0, kx_bounds=(-50, 50), kr_bounds=(-50, 50))
    ctl = ScalarMRAC(cfg, u_limits=(-1e3, 1e3))
    if not adapt:
        cfg_fixed = MRACConfig(**{**cfg.__dict__, "gamma_x": 0.0, "gamma_r": 0.0, "sigma": 0.0})
        ctl = ScalarMRAC(cfg_fixed, u_limits=(-1e3, 1e3))
    kxs, krs = ideal_gains(a, b, cfg.a_m, cfg.b_m)
    x, n = 0.0, int(T / dt)
    out = {k: np.zeros(n) for k in ("t", "x", "xm", "r", "e", "V", "kx", "kr")}
    for i in range(n):
        t = i * dt
        r = float(ref_fn(t))
        u = ctl.step(r, x, dt)
        x += dt * (a * x + b * u)
        for k, v in zip(out, (t, x, ctl.xm, r, ctl.e,
                              mrac_lyapunov(ctl.e, ctl.kx, ctl.kr, kxs, krs, b, cfg.gamma_x or 1.0, cfg.gamma_r or 1.0),
                              ctl.kx, ctl.kr)):
            out[k][i] = v
    return out
