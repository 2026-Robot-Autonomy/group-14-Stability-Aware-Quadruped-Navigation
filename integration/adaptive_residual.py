"""Experimental state-dependent residual and command supervisor."""
from dataclasses import dataclass
import numpy as np

@dataclass
class AdaptiveConfig:
    enabled: bool = False
    safety: bool = False
    gain_min: float = 0.25
    gain_max: float = 0.5
    tilt_warn: float = 8.0
    tilt_high: float = 15.0
    rate_warn: float = 40.0
    rate_high: float = 100.0
    lateral_error_high: float = 0.25
    release_tau: float = 0.5

    def __post_init__(self):
        if not 0 <= self.gain_min <= self.gain_max <= 1:
            raise ValueError("Invalid adaptive gain bounds")
        if not 0 <= self.tilt_warn < self.tilt_high or not 0 <= self.rate_warn < self.rate_high or self.lateral_error_high <= 0 or self.release_tau <= 0:
            raise ValueError("Invalid stability thresholds")

class AdaptiveResidual:
    def __init__(self, cfg):
        self.cfg = cfg
        self.risk = 0.0
        self.low_support = 0.0

    def update(self, st, command, dt):
        c = self.cfg
        tilt = float(np.max(np.abs(np.degrees(st.rpy[:2]))))
        rate = float(np.max(np.abs(np.degrees(st.ang_vel_b[:2]))))
        error = abs(float(command[1] - st.lin_vel_b[1]))
        contacts = int(np.sum(st.foot_contact))
        self.low_support = self.low_support + dt if contacts < 2 else 0.0
        tilt_risk = np.clip((tilt-c.tilt_warn)/(c.tilt_high-c.tilt_warn),0,1)
        rate_risk = np.clip((rate-c.rate_warn)/(c.rate_high-c.rate_warn),0,1)
        # Rate, tracking and contact signals corroborate tilt; normal trot can have brief low support.
        corroboration = max(rate_risk, min(error/c.lateral_error_high,1), min(self.low_support/0.12,1))
        instant = float(max(tilt_risk, 0.5*tilt_risk*corroboration + 0.5*rate_risk))
        self.risk = max(instant, self.risk*np.exp(-dt/c.release_tau))
        gain = c.gain_min + (c.gain_max-c.gain_min)*self.risk
        scale = np.array([1-0.5*self.risk, 1-0.8*self.risk, 1-0.8*self.risk]) if c.safety else np.ones(3)
        return gain, scale, self.risk
