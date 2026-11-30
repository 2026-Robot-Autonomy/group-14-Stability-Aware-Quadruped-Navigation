import numpy as np
from locomotion.forward_kinematics import LegGeometry, leg_fk_hip
from locomotion.inverse_kinematics import leg_ik_hip
from locomotion.jacobian import leg_jacobian


def test_home_pose_is_under_hip():
    for leg in ("FR", "FL", "RR", "RL"):
        g = LegGeometry.default(leg)
        p = leg_fk_hip(g, [0.0, 0.9, -1.8])
        assert abs(p[0]) < 1e-9 and abs(p[1] - g.y0) < 1e-9 and p[2] < -0.25


def test_ik_round_trip():
    rng = np.random.default_rng(0)
    for leg in ("FR", "FL"):
        g = LegGeometry.default(leg)
        for _ in range(200):
            q = np.array([rng.uniform(-0.5, 0.5), rng.uniform(0.3, 1.6), rng.uniform(-2.5, -1.0)])
            q_ik = leg_ik_hip(g, leg_fk_hip(g, q), clip=False)
            assert np.allclose(leg_fk_hip(g, q_ik), leg_fk_hip(g, q), atol=1e-9)
            assert np.allclose(q_ik, q, atol=1e-6)


def test_jacobian_matches_finite_difference():
    g = LegGeometry.default("FL")
    q = np.array([0.1, 0.8, -1.7])
    J = leg_jacobian(g, q)
    Jn = np.zeros((3, 3))
    for k in range(3):
        d = np.zeros(3); d[k] = 1e-6
        Jn[:, k] = (leg_fk_hip(g, q + d) - leg_fk_hip(g, q - d)) / 2e-6
    assert np.allclose(J, Jn, atol=1e-6)
