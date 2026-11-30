# Adaptive residual and safety supervision

Group 14 · Robot Autonomy 2026 · Stability-Aware Quadruped Navigation

The controller measures maximum absolute roll/pitch angle, maximum absolute roll/pitch angular rate, lateral velocity tracking error and duration of low foot support. Define normalized tilt and rate risks by clipping linear ramps over 8–15 degrees and 40–100 degrees/s respectively. Corroboration is the maximum of rate risk, lateral error divided by 0.25 m/s (clipped), and low-support duration divided by 0.12 s (clipped). Instantaneous risk is the maximum of tilt risk and half the product of tilt risk and corroboration plus half the rate risk. Risk has a fast attack and exponential release with time constant 0.5 s.

Residual gain is $g=0.25+0.25R$ for risk $R\in[0,1]$. The filtered action uses an exponential moving average with alpha 0.2. The safety supervisor scales forward command by $1-0.5R$ and lateral/yaw commands by $1-0.8R$ before command smoothing. These mechanisms are optional and independently switchable for ablations. They are heuristic stability measures, not formal safety certificates.

**Source:** `integration/adaptive_residual.py`, `integration/nav_stack.py`.

**Evidence:** 10/10 proposed benchmark successes; mean recovery 1.668 s versus classical 3.188 s (47.68% reduction). Development seeds are not independent held-out tests.

![Recovery comparison](../results/final_research_figures/02_recovery_time.png)

[Documentation index](README.md) · [Project README](../README.md)
