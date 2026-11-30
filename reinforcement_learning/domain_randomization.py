"""Physics randomisation (friction, payload, motor strength)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class DRConfig:
    friction: tuple = (0.4, 1.3)
    mass_scale: tuple = (0.9, 1.3)       # trunk payload
    motor_scale: tuple = (0.9, 1.1)


class DomainRandomizer:
    def __init__(self, cfg: DRConfig | None = None):
        self.cfg = cfg or DRConfig()

    def apply(self, sim, rng: np.random.Generator) -> dict:
        c = self.cfg
        sim.reset_randomization()
        p = dict(mu=float(rng.uniform(*c.friction)), mass=float(rng.uniform(*c.mass_scale)),
                 motor=float(rng.uniform(*c.motor_scale)))
        sim.set_friction(p["mu"], nominal=True)
        sim.set_trunk_mass_scale(p["mass"])
        sim.torque_scale = p["motor"]
        return p
