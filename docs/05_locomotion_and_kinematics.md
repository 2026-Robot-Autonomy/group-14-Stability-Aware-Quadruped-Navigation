# Locomotion and kinematics

Group 14 · Robot Autonomy 2026 · Stability-Aware Quadruped Navigation

Diagonal legs share phase offsets [0, 0.5, 0.5, 0]. The stance phase moves the feet relative to the body; the swing phase uses a smooth cycloidal trajectory and terrain-aware touchdown height. Raibert-style placement combines desired velocity and measured velocity error, with gain 0.12 and horizontal step clipping at 0.14 m. Roll/pitch feedback, filtered foot velocity, early contact handling and bounded ground search improve robustness. IK converts foot targets to joint targets; PD feedback applies joint torques using position and velocity errors. The conceptual law is $\tau=K_p(q_d-q)+K_d(\dot q_d-\dot q)$, subject to actuator limits.

**Source:** `locomotion/trot_gait.py`, `locomotion/inverse_kinematics.py`, `locomotion/forward_kinematics.py`, `locomotion/pd_controller.py`, `locomotion/jacobian.py`.

**Verification:** three kinematics tests passed; FK discrepancy reported 0.00 mm, IK round trip 3.33e-16 rad, Jacobian discrepancy 1.72e-11.

[Documentation index](README.md) · [Project README](../README.md)
