"""Maximum-likelihood estimators (Gaussian) and two small robotics applications."""
from __future__ import annotations

import numpy as np


def gaussian_mle(X: np.ndarray):
    """mu = mean, Sigma = (1/N) sum (x-mu)(x-mu)^T  (the MLE, not the unbiased estimate)."""
    X = np.atleast_2d(X)
    mu = X.mean(0)
    d = X - mu
    return mu, d.T @ d / X.shape[0]


def gaussian_loglik(X, mu, Sigma) -> float:
    X = np.atleast_2d(X)
    d = X.shape[1]
    diff = X - mu
    sol = np.linalg.solve(Sigma, diff.T).T
    _, logdet = np.linalg.slogdet(Sigma)
    return float(-0.5 * np.sum(diff * sol) - 0.5 * X.shape[0] * (d * np.log(2 * np.pi) + logdet))


def terrain_height_mle(heights: np.ndarray):
    """Mean/std of local terrain height (roughness parameters)."""
    mu, S = gaussian_mle(np.asarray(heights).reshape(-1, 1))
    return float(mu[0]), float(np.sqrt(S[0, 0]))


def first_order_plant_mle(cmd: np.ndarray, vel: np.ndarray, dt: float):
    """Fit v_{k+1} = v_k + dt (a v_k + b u_k) + N(0, s^2): least squares == Gaussian MLE.
    Returns (a, b); use as a_nom, b_nom of the MRAC."""
    dv = (vel[1:] - vel[:-1]) / dt
    Phi = np.stack([vel[:-1], cmd[:-1]], 1)
    theta, *_ = np.linalg.lstsq(Phi, dv, rcond=None)
    return float(theta[0]), float(theta[1])
