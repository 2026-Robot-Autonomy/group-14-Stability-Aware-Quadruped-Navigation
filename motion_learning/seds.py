"""SEDS-style globally stable dynamical system  xd = f(x) = sum_k h_k(x) A_k (x - x*).

h_k(x) = pi_k N(x | mu_k, Sigma_k) / sum_j(...).  Stability is guaranteed by construction through
V(x) = |x - x*|^2 / 2 :  A_k = -(M_k M_k^T + eps I) + (W_k - W_k^T)  =>  A_k + A_k^T < 0 for all k, hence
V' = sum_k h_k (x-x*)^T A_k (x-x*) < 0.  Parameters are fitted by minimising the velocity MSE (SEDS-MSE).
"""
from __future__ import annotations

import numpy as np
import torch

from motion_learning.gmm import kmeans


class SEDS:
    def __init__(self, K: int = 4, dim: int = 2, eps: float = 1e-2, seed: int = 0):
        self.K, self.d, self.eps, self.seed = K, dim, eps, seed

    # ------------------------------------------------------------------ model
    def _build(self, Xs):
        K, d = self.K, self.d
        rng = np.random.default_rng(self.seed)
        C, _ = kmeans(Xs, K, rng)
        self.logit_pi = torch.zeros(K, requires_grad=True)
        self.mu = torch.tensor(C, dtype=torch.float32, requires_grad=True)
        self.L_raw = torch.zeros(K, d, d, requires_grad=True)
        self.M = (np.sqrt(1 - self.eps) * torch.eye(d)).repeat(K, 1, 1).clone().requires_grad_(True)
        self.W = torch.zeros(K, d, d, requires_grad=True)
        with torch.no_grad():
            self.L_raw += 0.5 * torch.eye(d)

    def _params(self):
        d = self.d
        tril = torch.tril(self.L_raw, -1)
        diag = torch.nn.functional.softplus(torch.diagonal(self.L_raw, dim1=1, dim2=2)) + 1e-3
        L = tril + torch.diag_embed(diag)
        A = -(self.M @ self.M.transpose(1, 2) + self.eps * torch.eye(d)) + (self.W - self.W.transpose(1, 2))
        return L, A

    def _f_scaled(self, xs):
        L, A = self._params()
        mvn = torch.distributions.MultivariateNormal(self.mu, scale_tril=L)
        logp = mvn.log_prob(xs[:, None, :]) + torch.log_softmax(self.logit_pi, 0)
        h = torch.softmax(logp, dim=1)
        Ax = torch.einsum("kij,mj->mki", A, xs)
        return torch.einsum("mk,mki->mi", h, Ax)

    # ------------------------------------------------------------------ API
    def fit(self, X: np.ndarray, Xd: np.ndarray, goal, iters: int = 3000, lr: float = 0.02, verbose: bool = False):
        torch.manual_seed(self.seed)
        self.goal = np.asarray(goal, float)
        self.scale = float(np.abs(X - self.goal).max()) + 1e-9
        Xs = ((X - self.goal) / self.scale).astype(np.float32)
        Vs = (Xd / self.scale).astype(np.float32)
        self._build(Xs)
        params = [self.logit_pi, self.mu, self.L_raw, self.M, self.W]
        opt = torch.optim.Adam(params, lr=lr)
        xt, vt = torch.as_tensor(Xs), torch.as_tensor(Vs)
        self.loss_history = []
        for it in range(iters):
            opt.zero_grad()
            loss = torch.mean(torch.sum((self._f_scaled(xt) - vt) ** 2, 1))
            loss.backward()
            opt.step()
            self.loss_history.append(float(loss.detach()))
            if verbose and it % 500 == 0:
                print(f"SEDS iter {it} loss {float(loss):.5f}")
        return self

    def velocity(self, x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(np.asarray(x, float))
        xs = torch.as_tensor(((x - self.goal) / self.scale).astype(np.float32))
        with torch.no_grad():
            return self.scale * self._f_scaled(xs).numpy()

    def simulate(self, x0, dt: float = 0.05, steps: int = 400) -> np.ndarray:
        x = np.asarray(x0, float).copy()
        traj = [x.copy()]
        for _ in range(steps):
            x = x + dt * self.velocity(x)[0]
            traj.append(x.copy())
        return np.array(traj)
