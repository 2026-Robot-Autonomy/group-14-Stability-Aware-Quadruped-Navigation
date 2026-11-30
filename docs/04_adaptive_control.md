# Model reference adaptive control

Group 14 · Robot Autonomy 2026 · Stability-Aware Quadruped Navigation

MRAC adapts the three body velocity channels (forward, lateral, yaw) independently. For a surrogate scalar plant $\dot x=ax+bu$, reference model $\dot x_m=a_m x_m+b_m r$, and error $e=x-x_m$, the command is $u=k_x x+k_r r$. The nominal gradient adaptation is $\dot k_x=-\gamma_x\operatorname{sgn}(b)xe$ and $\dot k_r=-\gamma_r\operatorname{sgn}(b)re$. Practical implementation adds dead-zone, leakage, gain projection and command clipping. The nominal reference model uses $a_m=-3$, $b_m=3$. The ideal scalar Lyapunov argument does not establish global stability of the complete nonlinear robot.

**Source:** `adaptive_control/mrac.py`, `adaptive_control/lyapunov.py`, `adaptive_control/disturbance.py`.

**Verification:** convergence/Lyapunov and adaptive-versus-fixed tests passed. The scalar reference-model analysis is not a proof for the complete robot.

[Documentation index](README.md) · [Project README](../README.md)
