# Model predictive control

Group 14 · Robot Autonomy 2026 · Stability-Aware Quadruped Navigation

MPC tracks the planned route using a simplified body-motion model and a finite-horizon optimization. Its objective balances state tracking, command effort and command changes subject to motion and obstacle constraints. A conceptual objective is $\sum_k (\|x_k-x_k^{ref}\|_Q^2+\|u_k\|_R^2+\|\Delta u_k\|_S^2)$. This is a schematic formulation, not a transcription of every solver term. Rectangular obstacles are represented by covering circles for local constraints. The optimizer is repeatedly solved using measured state, and only the current command is applied.

**Source:** `predictive_control/mpc.py`, `predictive_control/trajectory_tracker.py`, `predictive_control/robot_model.py`.

**Verification:** `test_mpc_tracks_and_avoids` passed. Final demo mean solver time 2.14 ms, maximum 80.70 ms; no hard real-time guarantee.

[Documentation index](README.md) · [Project README](../README.md)
