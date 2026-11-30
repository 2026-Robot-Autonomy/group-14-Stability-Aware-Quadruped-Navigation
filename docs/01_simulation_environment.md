# Simulation environment

Group 14 · Robot Autonomy 2026 · Stability-Aware Quadruped Navigation

The Go1 has four legs and twelve actuated joints. MuJoCo supplies rigid-body dynamics, contacts, terrain heights and robot state. The navigation challenge combines rough ground, stepping stones, stairs, obstacles, a low-friction region and an external lateral force. The original benchmark uses a 12 m by 6 m arena with a 0.05 m map grid, start (-5, 0) and goal (5.3, -0.6). Rough terrain has approximately 0.035 m height noise; stones have 0.25 m tiles and up to 0.05 m height; stairs rise in 0.04 m increments with 0.4 m tread width. The low-friction strip spans x=-1 to 0 m with friction coefficient 0.5. A lateral force of -25 N is applied for 0.2 s starting at simulation time 6 s. The separate demonstration scenario uses staggered obstacles and a more visually informative route.

| Timing / geometry | Value |
|---|---|
| Physics integration | 0.002 s (500 Hz) |
| Policy/control interval | 0.02 s (50 Hz) |
| IK decimation | 5 physics steps |
| Nominal body height | 0.27 m |
| Nominal policy gait frequency | 2 Hz |
| Nominal policy step height | 0.10 m |
| Trot duty factor | 0.60 |

![Demonstration terrain and route](../results/final_research_figures/demo_map.png)

**Source:** `simulation/terrain_generator.py`, `simulation/scenarios.py`, `simulation/mujoco_env.py`, `simulation/robot_state.py`, `simulation/contact_sensor.py`.

**Verification:** self-check terrain ray-cast discrepancy 0.2 mm; standing and walking without trunk contact. Simulator pose and terrain map are supplied directly; no onboard perception is claimed.

[Documentation index](README.md) · [Project README](../README.md)
