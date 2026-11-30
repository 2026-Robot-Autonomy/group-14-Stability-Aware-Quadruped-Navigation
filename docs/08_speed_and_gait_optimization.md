# Speed and gait optimization

Group 14 · Robot Autonomy 2026 · Stability-Aware Quadruped Navigation

The optimized navigation mode raises reference speed from 0.30 to 0.38 m/s and maximum forward command from 0.35 to 0.45 m/s. Fast mode anticipates roughness, height edges, slope, friction, obstacle clearance, upcoming curvature and heading mismatch. The final V2 scheduler samples a corridor along the route from -0.25 to +0.60 m, using a 0.05 m sampling interval and ±0.20 m lateral offsets. Nominal limits are 0.55 m/s on flat terrain, 0.48 on rough terrain, 0.43 on stones, 0.38 on stairs and 0.35 for sharp turns; overlapping constraints select the lower limit. A braking envelope with nominal deceleration 0.35 m/s² anticipates upcoming restrictions.

The final gait extension schedules base frequency from 2 Hz at speeds up to 0.30 m/s to 2.2 Hz at 0.40, 2.4 Hz at 0.50 and 2.6 Hz at 0.60, with 0.25 s smoothing. Learned residuals remain active. This reduces attitude excursions in the final demo but increases energy consumption. No claim of optimal speed or energy is made.

**Source:** `integration/adaptive_speed.py`, `reinforcement_learning/go1_env.py`, `integration/nav_stack.py`.

**Evidence:** final seed-6 demo 42.44 s, roll 6.91°, pitch 4.21°, energy 8221.28 J. Compared with Fast V2, attitude improved but energy increased. Historical V1 is not necessarily reproducible from current code.

![Demo time](../results/final_research_figures/18_demo_time.png)

[Documentation index](README.md) · [Project README](../README.md)
