# Experimental evaluation

Group 14 · Robot Autonomy 2026 · Stability-Aware Quadruped Navigation

### Quantitative Results — Primary benchmark

Six configurations, ten seeds each (0–9), with push disturbances and MRAC enabled. Values are means across the recorded runs; roll and pitch are means of per-run maxima.

| Controller | Success | Falls | Recovery (s) | Max roll (°) | Max pitch (°) | Velocity RMSE (m/s) | Trajectory RMSE (m) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Classical (no RL) | 10/10 | 0 | 3.188 | 9.35 | 5.42 | 0.13680 | 0.01628 |
| Fixed gain 0.25 | 9/10 | 1 | 1.818 | 15.62 | 5.87 | 0.13968 | 0.01974 |
| Fixed gain 0.50 | 10/10 | 0 | 2.510 | 8.80 | 5.75 | 0.13884 | 0.01670 |
| Fixed gain + safety | 10/10 | 0 | 2.520 | 10.58 | 6.18 | 0.14154 | 0.01702 |
| Adaptive residual | 10/10 | 0 | 1.716 | 10.07 | 5.75 | 0.13709 | 0.01643 |
| **Adaptive residual + safety** | **10/10** | **0** | **1.668** | **9.01** | **4.92** | **0.13456** | **0.01598** |

All configurations recorded zero collisions. The proposed controller reduced mean recovery time by **47.68%** relative to the classical controller and **33.55%** relative to fixed gain 0.50. The classical controller also achieved 100% success; the primary benefit observed here is faster recovery rather than increased success over that baseline.

![Recovery comparison](../results/final_research_figures/02_recovery_time.png)

![Success comparison](../results/final_research_figures/01_success.png)

[Raw benchmark runs](../results/final_research_figures/benchmark_runs.csv) · [Summary statistics](../results/final_research_figures/benchmark_summary.csv) · [Successful-run energy summary](../results/final_research_figures/successful_only_summary.csv)

### Final demonstration — seed 6 only

| Metric | Optimized demo | Fast V1 | Fast V2 | Final adaptive gait |
|---|---:|---:|---:|---:|
| Mission time (s) | 45.46 | 49.52 | 42.62 | 42.44 |
| Maximum roll (°) | 9.73 | 11.27 | 11.86 | 6.91 |
| Maximum pitch (°) | 4.96 | 6.28 | 7.93 | 4.21 |
| Recovery (s) | 1.54 | 0.72 | 1.56 | 1.42 |
| Energy (J) | 7736.73 | 8004.44 | 7621.09 | 8221.28 |
| Cost of transport | 4.130 | 4.223 | 4.050 | 4.425 |
| Falls / collisions | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |

The final robot traveled 14.86 m in 42.44 s (mission-average path speed approximately 0.350 m/s, not mean body-frame forward velocity). Adaptive gait reduced maximum roll by 41.7% and pitch by 46.9% compared with Fast V2, while increasing energy consumption by approximately 7.9%.

![Mission time](../results/final_research_figures/18_demo_time.png)

![Roll comparison](../results/final_research_figures/20_demo_max_roll_deg.png)

![Energy trade-off](../results/final_research_figures/22_demo_energy_J.png)

[Demo comparison data](../results/final_research_figures/demo_comparison.csv)

### Additional evaluation details and metric definitions

- Mission distance: sum of planar displacement between successive logged positions.
- Velocity RMSE: root mean squared planar velocity error, excluding the first 25 samples in the available metric implementation.
- Trajectory RMSE: root mean squared cross-track error.
- Recovery: elapsed time after push ends until planar velocity error stays below 0.15 m/s for 0.5 s; unrecovered pushes are separately recorded.
- Energy: integral of logged power; cost of transport is energy divided by mass × gravity × distance.
- Slip: mean logged slip normalized by stance contact count (minimum denominator one).
- Collision: recorded obstacle-distance threshold below 0.15 m in the available metrics implementation; this is a proxy rather than proof of all possible contact events.
- Roll/pitch: maximum absolute attitude angles per mission. Reported benchmark means average these per-run maxima.

### Extended benchmark statistics

| Configuration | Recovery mean ± SD (s) | Slip | Energy (J, all runs) | CoT | Mission time (s) |
|---|---:|---:|---:|---:|---:|
| Classical | 3.188 ± 2.847 | 0.03324 | 7074.20 | 4.444 | 45.77 |
| Fixed 0.25 | 1.818 ± 1.105 | 0.03478 | 6556.90 | 4.405 | 42.63 |
| Fixed 0.50 | 2.510 ± 1.399 | 0.03425 | 6988.84 | 4.377 | 45.67 |
| Fixed + safety | 2.520 ± 1.273 | 0.03463 | 7067.99 | 4.402 | 46.23 |
| Adaptive | 1.716 ± 0.859 | 0.03475 | 7025.34 | 4.409 | 45.68 |
| Adaptive + safety | 1.668 ± 0.812 | 0.03406 | 7008.47 | 4.410 | 45.80 |

Energy and time for fixed gain 0.25 include its prematurely terminated mission; use the successful-only CSV for fair energy comparisons. Error bars in the benchmark plots represent sample standard deviations, not confidence intervals.

### Complete demonstration metrics (seed 6)

| Metric | Optimized demo | Fast V1 | Fast V2 | Adaptive gait |
|---|---:|---:|---:|---:|
| distance | 14.9863 | 15.1617 | 15.0516 | 14.8634 |
| time | 45.4600 | 49.5200 | 42.6200 | 42.4400 |
| average_speed | 0.3297 | 0.3062 | 0.3532 | 0.3502 |
| vel_rmse | 0.1328 | 0.1473 | 0.1666 | 0.1587 |
| traj_rmse | 0.0202 | 0.0193 | 0.0288 | 0.0283 |
| slip | 0.0393 | 0.0369 | 0.0443 | 0.0389 |
| energy_J | 7736.7337 | 8004.4357 | 7621.0858 | 8221.2780 |
| cot | 4.1296 | 4.2231 | 4.0502 | 4.4245 |
| min_obstacle_dist | 0.9000 | 0.9014 | 0.9124 | 0.9179 |
| mpc_time_mean_ms | 3.1139 | 12.7155 | 9.2519 | 2.1403 |
| mpc_time_max_ms | 146.0180 | 205.8096 | 98.0891 | 80.6951 |
| recovery_time | 1.5400 | 0.7200 | 1.5600 | 1.4200 |
| max_roll_deg | 9.7318 | 11.2736 | 11.8596 | 6.9110 |
| max_pitch_deg | 4.9634 | 6.2761 | 7.9325 | 4.2115 |
| success | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| fell | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| collision | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| unrecovered_pushes | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

### Failure analysis and design decisions

On seed 6, fixed gain 0.25 fell at 16 s, well after the push at 6 s. Roll grew from -13.18 degrees at 15.2 s to -62.66 degrees at 16 s. The final half-second showed reduced foot support (mean 1.58 contacts versus 2.50 for the successful fixed gain 0.50 run) and a lateral tracking mismatch. These observations motivate stability-aware modulation; they do not prove a single causal mechanism. Fast V1 was too conservative (49.52 s versus 45.46 s for the optimized demo). V2 improved mission time to 42.62 s but increased maximum roll to 11.86 degrees. Adaptive gait reduced roll to 6.91 degrees and pitch to 4.21 degrees, with energy rising from 7621.09 J to 8221.28 J. The final choice prioritizes stability and demonstration quality over minimum energy.

### Data provenance

The final archive contains 85 recorded experiment entries, including development trials and a repeated presentation run. The primary benchmark selects one run per configuration and seed (60 total). The speed/gait comparison selects four demonstration configurations on seed 6, excluding the repeated presentation recording. Raw records and processed tables should be retained alongside the plots. Fast V1 and V2 have identical CLI flags and are distinguished by their recorded durations and development history.

Raw and summarized results are under `results/final_research_figures/`. Keep the 60 primary runs separate from the single-seed demonstration extensions.

![Seed recovery](../results/final_research_figures/10_seed_recovery.png)

[Documentation index](README.md) · [Project README](../README.md)
