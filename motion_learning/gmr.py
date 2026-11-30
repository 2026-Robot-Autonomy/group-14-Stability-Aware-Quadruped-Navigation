"""Gaussian Mixture Regression: E[x_out | x_in] from a joint GMM (used as an autonomous DS xd = f(x))."""
from __future__ import annotations

import numpy as np
from scipy.special import logsumexp

from motion_learning.gmm import GMM


class GMR:
    def __init__(self, gmm: GMM, in_idx, out_idx):
        self.g, self.i, self.o = gmm, list(in_idx), list(out_idx)

    def predict(self, Xin: np.ndarray) -> np.ndarray:
        Xin = np.atleast_2d(Xin)
        g, i, o = self.g, self.i, self.o
        K = g.K
        logh = np.zeros((len(Xin), K))
        mean_k = np.zeros((K, len(Xin), len(o)))
        for k in range(K):
            Sii = g.Sigma[k][np.ix_(i, i)]
            Soi = g.Sigma[k][np.ix_(o, i)]
            diff = Xin - g.mu[k][i]
            sol = np.linalg.solve(Sii, diff.T)
            _, logdet = np.linalg.slogdet(Sii)
            logh[:, k] = np.log(g.pi[k] + 1e-300) - 0.5 * np.sum(diff * sol.T, 1) - 0.5 * logdet
            mean_k[k] = g.mu[k][o] + (Soi @ sol).T
        h = np.exp(logh - logsumexp(logh, axis=1)[:, None])
        return np.einsum("nk,kno->no", h, mean_k)

    def simulate(self, x0, dt: float = 0.05, steps: int = 400) -> np.ndarray:
        x = np.asarray(x0, float).copy()
        traj = [x.copy()]
        for _ in range(steps):
            x = x + dt * self.predict(x)[0]
            traj.append(x.copy())
        return np.array(traj)
