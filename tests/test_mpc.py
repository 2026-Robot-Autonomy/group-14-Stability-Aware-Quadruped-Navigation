import numpy as np
import pytest

pytest.importorskip("cvxpy")
from predictive_control.mpc import MPCConfig, MPCController


def test_mpc_tracks_and_avoids():
    cfg = MPCConfig()
    mpc = MPCController(cfg)
    N = cfg.N
    pref = np.stack([np.linspace(0.05, 0.75, N) * 2, np.zeros(N)], 1) + np.array([-2.0, 0.0])
    vref = np.tile([0.5, 0.0], (N, 1))
    u, info = mpc.solve([-2.0, 0, 0, 0], pref, vref, None)
    assert info["status"].startswith("optimal") and u[0] > 0
    circ = np.array([[-1.0, 0.0, 0.2]])
    mpc.reset()
    u2, info2 = mpc.solve([-2.0, 0, 0.4, 0], pref, vref, circ)
    assert info2["status"].startswith("optimal")
