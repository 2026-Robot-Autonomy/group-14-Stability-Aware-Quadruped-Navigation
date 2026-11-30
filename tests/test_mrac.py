import numpy as np
from adaptive_control.lyapunov import simulate_surrogate


def test_mrac_converges_and_lyapunov_decreases():
    ref = lambda t: 1.0 if (t // 5) % 2 == 0 else -0.5
    out = simulate_surrogate(a=-2.0, b=1.5, ref_fn=ref, T=40.0, dt=0.005)
    assert np.mean(np.abs(out["e"][-2000:])) < 0.05
    assert out["V"][-1] < out["V"][0]


def test_adaptive_beats_fixed():
    ref = lambda t: 1.0
    ad = simulate_surrogate(-2.0, 1.5, ref, adapt=True)
    fx = simulate_surrogate(-2.0, 1.5, ref, adapt=False)
    assert np.mean(np.abs(ad["e"][-1000:])) < np.mean(np.abs(fx["e"][-1000:]))
