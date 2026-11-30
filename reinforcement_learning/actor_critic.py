"""Actor-critic network, running observation normaliser, checkpoint I/O."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class RunningMeanStd:
    def __init__(self, shape, eps: float = 1e-4):
        self.mean, self.var, self.count = np.zeros(shape), np.ones(shape), eps

    def update(self, x: np.ndarray) -> None:
        x = np.asarray(x, float).reshape(-1, *self.mean.shape)
        bm, bv, bc = x.mean(0), x.var(0), x.shape[0]
        d, tot = bm - self.mean, self.count + bc
        self.mean = self.mean + d * bc / tot
        m2 = self.var * self.count + bv * bc + d ** 2 * self.count * bc / tot
        self.var, self.count = m2 / tot, tot

    def normalize(self, x, clip: float = 10.0):
        return np.clip((x - self.mean) / np.sqrt(self.var + 1e-8), -clip, clip)

    def state(self) -> dict:
        return dict(mean=self.mean, var=self.var, count=self.count)

    def load(self, s: dict) -> None:
        self.mean, self.var, self.count = s["mean"], s["var"], s["count"]


def _mlp(inp, hidden, out, out_gain):
    layers, d = [], inp
    for h in hidden:
        lin = nn.Linear(d, h)
        nn.init.orthogonal_(lin.weight, np.sqrt(2)); nn.init.zeros_(lin.bias)
        layers += [lin, nn.ELU()]
        d = h
    last = nn.Linear(d, out)
    nn.init.orthogonal_(last.weight, out_gain); nn.init.zeros_(last.bias)
    return nn.Sequential(*layers, last)


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden=(128, 128), log_std_init: float = -1.0):
        super().__init__()
        self.actor = _mlp(obs_dim, hidden, act_dim, 0.01)     # small init: initial policy ~ baseline gait
        self.critic = _mlp(obs_dim, hidden, 1, 1.0)
        self.log_std = nn.Parameter(torch.full((act_dim,), log_std_init))

    def forward(self, obs):
        mean = torch.tanh(self.actor(obs))
        std = torch.exp(self.log_std.clamp(-4.0, 0.5)).expand_as(mean)
        return torch.distributions.Normal(mean, std), self.critic(obs).squeeze(-1)

    def value(self, obs):
        return self.critic(obs).squeeze(-1)


def save_checkpoint(path, model: ActorCritic, rms: RunningMeanStd, meta: dict | None = None) -> None:
    torch.save(dict(model=model.state_dict(), rms=rms.state(), obs_dim=rms.mean.shape[0],
                    act_dim=model.log_std.shape[0], meta=meta or {}), path)


class LoadedPolicy:
    """Deterministic policy wrapper: obs (np) -> action (np)."""

    def __init__(self, path):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.model = ActorCritic(ck["obs_dim"], ck["act_dim"])
        self.model.load_state_dict(ck["model"])
        self.model.eval()
        self.rms = RunningMeanStd((ck["obs_dim"],))
        self.rms.load(ck["rms"])
        self.act_dim = ck["act_dim"]

    def __call__(self, obs) -> np.ndarray:
        with torch.no_grad():
            o = torch.as_tensor(self.rms.normalize(np.asarray(obs, float)), dtype=torch.float32)
            dist, _ = self.model(o)
            return dist.mean.numpy().astype(np.float64)
