import numpy as np
import pytest
from motion_learning.demonstrations import stack_demos, synthetic_demos
from motion_learning.gmm import GMM
from motion_learning.gmr import GMR
from motion_learning.mle import gaussian_mle


def test_gaussian_mle():
    rng = np.random.default_rng(0)
    X = rng.multivariate_normal([1, -2], [[1, .3], [.3, 2]], 20000)
    mu, S = gaussian_mle(X)
    assert np.allclose(mu, [1, -2], atol=0.05) and np.allclose(S, [[1, .3], [.3, 2]], atol=0.1)


def test_em_monotone_and_gmr_shape():
    demos = synthetic_demos(6, (5, 0), 0)
    X, Xd = stack_demos(demos)
    J = np.hstack([X - np.array([5, 0]), Xd])
    g = GMM(4).fit(J)
    assert all(b >= a - 1e-6 for a, b in zip(g.history, g.history[1:]))
    assert GMR(g, [0, 1], [2, 3]).predict(J[:5, :2]).shape == (5, 2)


def test_seds_is_stable():
    pytest.importorskip("torch")
    from motion_learning.seds import SEDS
    demos = synthetic_demos(6, (5, 0), 0)
    X, Xd = stack_demos(demos)
    s = SEDS(4).fit(X, Xd, (5, 0), iters=800)
    for x0 in ([-5, 1.5], [-6, -2], [0, 3]):
        assert np.linalg.norm(s.simulate(np.array(x0, float), 0.05, 1500)[-1] - [5, 0]) < 0.3
