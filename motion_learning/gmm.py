"""Gaussian Mixture Model with EM (k-means initialisation, covariance regularisation)."""
from __future__ import annotations

import numpy as np
from scipy.special import logsumexp


def kmeans(X: np.ndarray, K: int, rng, iters: int = 50):
    C = X[rng.choice(len(X), K, replace=False)]
    for _ in range(iters):
        lab = np.argmin(((X[:, None, :] - C[None]) ** 2).sum(-1), 1)
        newC = np.array([X[lab == k].mean(0) if np.any(lab == k) else C[k] for k in range(K)])
        if np.allclose(newC, C):
            break
        C = newC
    return C, lab


class GMM:
    def __init__(self, K: int = 4, reg: float = 1e-6, seed: int = 0, max_iter: int = 200, tol: float = 1e-6):
        self.K, self.reg, self.max_iter, self.tol = K, reg, max_iter, tol
        self.rng = np.random.default_rng(seed)
        self.history: list[float] = []

    def _log_comp(self, X):
        out = np.zeros((len(X), self.K))
        d = X.shape[1]
        for k in range(self.K):
            diff = X - self.mu[k]
            L = np.linalg.cholesky(self.Sigma[k])
            z = np.linalg.solve(L, diff.T)
            out[:, k] = (np.log(self.pi[k] + 1e-300) - 0.5 * np.sum(z ** 2, 0)
                         - np.log(np.diag(L)).sum() - 0.5 * d * np.log(2 * np.pi))
        return out

    def fit(self, X: np.ndarray) -> "GMM":
        X = np.asarray(X, float)
        N, d = X.shape
        C, lab = kmeans(X, self.K, self.rng)
        self.mu = C.copy()
        self.pi = np.array([max(np.mean(lab == k), 1e-3) for k in range(self.K)])
        self.pi /= self.pi.sum()
        base = np.cov(X.T) + self.reg * np.eye(d)
        self.Sigma = np.array([np.cov(X[lab == k].T) + self.reg * np.eye(d) if np.sum(lab == k) > d + 1 else base
                               for k in range(self.K)])
        prev = -np.inf
        self.history = []
        for _ in range(self.max_iter):
            lc = self._log_comp(X)                                   # E-step
            ll = logsumexp(lc, axis=1)
            resp = np.exp(lc - ll[:, None])
            total = float(ll.sum())
            self.history.append(total)
            Nk = resp.sum(0) + 1e-10                                 # M-step
            self.pi = Nk / N
            self.mu = (resp.T @ X) / Nk[:, None]
            for k in range(self.K):
                diff = X - self.mu[k]
                self.Sigma[k] = (resp[:, k, None] * diff).T @ diff / Nk[k] + self.reg * np.eye(d)
            if abs(total - prev) < self.tol * max(1.0, abs(total)):
                break
            prev = total
        return self

    def loglik(self, X) -> float:
        return float(logsumexp(self._log_comp(np.asarray(X, float)), axis=1).sum())

    def bic(self, X) -> float:
        d = X.shape[1]
        n_par = self.K - 1 + self.K * d + self.K * d * (d + 1) / 2
        return float(-2 * self.loglik(X) + n_par * np.log(len(X)))

    def responsibilities(self, X) -> np.ndarray:
        lc = self._log_comp(np.asarray(X, float))
        return np.exp(lc - logsumexp(lc, axis=1)[:, None])
