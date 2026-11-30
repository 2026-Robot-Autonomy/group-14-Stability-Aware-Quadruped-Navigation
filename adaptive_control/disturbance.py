"""External pushes and friction zones (Environment D) + random push generator."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from simulation.terrain_generator import FrictionZone


@dataclass
class Push:
    t_start: float
    duration: float
    force: np.ndarray            # world-frame force [N]

    @property
    def t_end(self) -> float:
        return self.t_start + self.duration


class DisturbanceSchedule:
    def __init__(self, pushes: Sequence[Push] = (), zones: Sequence[FrictionZone] = ()):
        self.pushes = list(pushes)
        self.zones = list(zones)

    def push_force(self, t: float) -> np.ndarray:
        f = np.zeros(3)
        for p in self.pushes:
            if p.t_start <= t < p.t_end:
                f += p.force
        return f

    def zone_mu(self, xy) -> float | None:
        for z in self.zones:
            if z.contains(float(xy[0]), float(xy[1])):
                return z.mu
        return None

    def apply(self, sim, t: float, xy) -> None:
        sim.set_push(self.push_force(t))
        mu = self.zone_mu(xy)
        target = sim.nominal_mu if mu is None else mu
        if abs(target - sim.current_mu) > 1e-9:
            sim.set_friction(target)

    def push_windows(self):
        return [(p.t_start, p.t_end) for p in self.pushes]


def random_push_schedule(rng: np.random.Generator, horizon: float, max_pushes: int = 2,
                         f_range=(10.0, 35.0)) -> DisturbanceSchedule:
    pushes = []
    for _ in range(int(rng.integers(0, max_pushes + 1))):
        ang = rng.uniform(0, 2 * np.pi)
        mag = rng.uniform(*f_range)
        pushes.append(Push(rng.uniform(1.0, max(1.5, horizon - 1.0)), rng.uniform(0.1, 0.25),
                           np.array([mag * np.cos(ang), mag * np.sin(ang), 0.0])))
    return DisturbanceSchedule(pushes)
