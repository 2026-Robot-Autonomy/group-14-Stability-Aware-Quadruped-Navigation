# Terrain-aware dynamic programming

Group 14 · Robot Autonomy 2026 · Stability-Aware Quadruped Navigation

The terrain representation stores height, slope, local height discontinuity, roughness, obstacle occupancy, distance to obstacles and friction. The planner searches a discretized traversable map using accumulated transition costs. A generic Bellman recurrence is $J(s)=\min_{s'\in N(s)}[c(s,s')+J(s')]$. Costs favor short, smooth, traversable paths and penalize proximity to obstacles. The original terrain-cost configuration uses distance, height, slope, obstacle and friction weights 1, 6, 3, 1.5 and 1 respectively; obstacle decay length 0.50 m; maximum slope 0.45 and maximum step-up 0.15 m. Obstacle inflation and boundary clearance prevent planning through geometrically infeasible regions. The optimized variant reduces obstacle cost weight to 0.75 and decay length to 0.30 m; this changes the soft preference, not a guarantee of collision-free motion. The planner outputs waypoints for the trajectory tracker.

**Source:** `planning/dynamic_programming.py`, `planning/terrain_cost.py`, `planning/heightmap.py`.

**Verification:** obstacle avoidance, straight flat path and height interpolation tests passed. The soft obstacle cost is not a collision guarantee.

[Documentation index](README.md) · [Project README](../README.md)
