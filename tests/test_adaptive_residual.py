from types import SimpleNamespace
import numpy as np
import pytest
from integration.adaptive_residual import AdaptiveConfig, AdaptiveResidual
from experiments.robustness_ablation import RandomResidual


def state(tilt=0, rate=0):
    return SimpleNamespace(rpy=np.radians([tilt,0,0]), ang_vel_b=np.radians([rate,0,0]), lin_vel_b=np.zeros(3), foot_contact=np.ones(4))


def test_nominal_gain_and_scale():
    gain, scale, risk = AdaptiveResidual(AdaptiveConfig(enabled=True,safety=True)).update(state(),np.zeros(3),.02)
    assert gain == pytest.approx(.25)
    assert risk == 0
    np.testing.assert_allclose(scale,1)


def test_high_risk_and_release():
    monitor=AdaptiveResidual(AdaptiveConfig(enabled=True,safety=True))
    gain,scale,risk=monitor.update(state(20,120),np.zeros(3),.02)
    assert gain == pytest.approx(.5)
    assert risk == pytest.approx(1)
    np.testing.assert_allclose(scale,[.5,.2,.2])
    gain,scale,risk=monitor.update(state(),np.zeros(3),.02)
    assert risk == pytest.approx(np.exp(-.02/.5))
    assert .25 < gain < .5


def test_safety_disabled():
    _,scale,risk=AdaptiveResidual(AdaptiveConfig(enabled=True,safety=False)).update(state(20),np.zeros(3),.02)
    assert risk == 1
    np.testing.assert_allclose(scale,1)


def test_invalid_bounds():
    with pytest.raises(ValueError):
        AdaptiveConfig(gain_min=.6,gain_max=.5)


def test_random_residual_reproducible_and_bounded():
    a,b=RandomResidual(42,3),RandomResidual(42,3)
    for _ in range(20):
        x,y=a(None),b(None)
        np.testing.assert_array_equal(x,y)
        assert x.shape==(3,) and np.all(np.abs(x)<=1)
