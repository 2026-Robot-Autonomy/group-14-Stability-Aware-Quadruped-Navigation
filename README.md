# Stability-Aware Quadruped Navigation — Adaptive Residual A2C for Quadruped Locomotion

> **Course:** Robot Autonomy (2026) · **Group:** group-14

**Final video presentation:** Pending upload to `media/PPT/` or YouTube.  
**Presentation slides:** Pending upload to `media/PPT/`.

[Overview](#1-project-overview) · [Team](#2-team-members) · [Weekly progress](#3-weekly-progress) · [Results](#4-results) · [Reproduce](#5-how-to-reproduce) · [Documentation](docs/README.md)

**[Watch the final annotated simulation](media/videos/05_final_annotated_demo.mp4)**

## Project Team — Group 14

**Team Lead & Lead Implementation Developer:** Metla Gowtham Venkata Mahesh (24AI10037)

| No. | Name | Roll Number | Role |
|:---:|---|---|---|
| 1 | **Metla Gowtham Venkata Mahesh** | **24AI10037** | **Team Lead & Lead Implementation Developer** |
| 2 | Bokka Navadee Pavan | 24AI10019 | Adaptive Control & Stability |
| 3 | Pareddi Sai Dinesh Reddy | 24AI10041 | Locomotion & Kinematics |
| 4 | Mohammad Asad ur Rahman Nisar | 24AI10038 | Predictive Control & Tracking |
| 5 | Gande Rani | 24AI10008 | Terrain-Aware Planning |
| 6 | Hansini Arangi | 24AI10018 | Simulation & Experimental Evaluation |

The team lead reports primary responsibility for overall implementation and integration. The specialist roles below describe the proposed division of responsibilities; detailed individual attribution is subject to team confirmation.

## 1. Project Overview

**One-line summary:** Autonomous Unitree Go1 navigation across challenging terrain using terrain-aware planning, predictive and adaptive control, and stability-aware residual Advantage Actor-Critic (A2C) in MuJoCo.

- **Robot:** Unitree Go1
- **Simulator:** MuJoCo
- **RL algorithm:** Advantage Actor-Critic (A2C) with Generalized Advantage Estimation (GAE)
- **Task:** Navigate from start to goal across rough terrain, stepping stones, stairs, low-friction regions and obstacles while recovering from external pushes.

### Problem Statement

Quadruped navigation requires coordinated global planning, local tracking and stable foot placement. Terrain discontinuities, lateral disturbances and changing velocity commands can destabilize a fixed gait. We investigate whether a learned gait residual, moderated by stability-aware gain scheduling and command supervision, improves disturbance recovery without sacrificing navigation reliability.

### Approach

Our hybrid architecture combines a terrain-aware Dynamic Programming (DP) planner, Model Predictive Control (MPC), Model Reference Adaptive Control (MRAC), and a trained A2C policy. Rather than directly commanding joint torques, the policy adjusts an existing trot gait. A stability-risk estimator schedules the residual gain and a safety supervisor moderates velocity commands. Optional terrain-aware speed scheduling and velocity-dependent gait frequency extend the final demonstration.

```mermaid
flowchart TD
    A[Start and goal] --> B[DP global planner]
    T[Simulator terrain and obstacle maps] --> B
    B --> C[Path tracker and adaptive speed]
    T --> C
    C --> D[MPC]
    D --> E[MRAC]
    E --> F[Safety supervisor and command smoothing]
    F --> G[Adaptive trot gait]
    F --> H[A2C policy]
    H --> I[Adaptive residual gain and filtering]
    I --> G
    G --> J[Inverse kinematics]
    J --> K[Joint PD control]
    K --> L[Go1 in MuJoCo]
    L --> M[Robot state feedback]
    M --> D
    M --> E
    M --> F
    M --> H
    M --> I
```

| Item | Description |
|---|---|
| Observation space | 70 dimensions: projected gravity, body linear/angular velocities, commanded velocity, joint position offsets and velocities, previous action, gait phase, foot contacts and local terrain heights |
| Action space | 3 continuous gait residuals: frequency, step height and body height; nominal residual scales 0.20 Hz, 0.015 m and 0.010 m before gain scheduling |
| Reward | Exponential linear/angular velocity tracking and alive bonus; penalties for vertical velocity, body angular velocity, tilt, squared torque, action changes, height error, slip and termination |
| Episode termination | Trunk contact, excessive roll/pitch (1 rad), or body height less than 0.10 m above terrain; training timeout 8 s |
| Network | Separate actor and critic MLPs, each with two 128-unit ELU hidden layers; Gaussian policy with learned log standard deviation and tanh-bounded mean |
| Training | A2C with GAE, running observation normalization, terrain curriculum and CUDA acceleration |
| Control timing | Simulation step 0.002 s; policy step 0.02 s |

### Main contributions

- Stability-aware residual gain scheduling between 0.25 and 0.50, using tilt, angular velocity and corroborating lateral tracking/contact signals.
- Safety supervision that reduces commanded motion when estimated instability increases.
- Terrain-aware velocity scheduling and velocity-dependent gait frequency, evaluated as optional demonstration extensions.
- A six-configuration, ten-seed comparative benchmark and a telemetry-enabled autonomous mission demonstration.

### Executive summary and key achievements

| Achievement | Evidence |
|---|---|
| Learned locomotion | 1,536,000 environment steps; 3,840 completed episodes |
| Comparative evaluation | 80 comparative runs: 60 development runs and 20 held-out runs; 79 successful missions |
| Disturbance recovery | 47.68% observed mean reduction versus classical navigation on development seeds; exploratory, not statistically significant |
| Held-out evaluation | 20/20 successful missions; learned residual mean recovery 1.440 s versus random residual 2.292 s |
| Verification | 17 regression tests defined (12 original and 5 new passed separately); CI workflow configured |
| Evidence | 35 research figures, 11 technical chapters, 5 simulation videos |
| Final benchmark reliability | 10/10 successful missions with adaptive residual and safety |
| Final demonstration | 14.86 m in 42.44 s, zero recorded falls and collisions |
| Adaptive gait | 41.7% lower maximum roll and 46.9% lower maximum pitch versus Fast V2 on seed 6 |

**Navigation is not end-to-end RL:** global planning and body velocity control remain model-based. A2C learns a compact residual over an engineered gait. The optional speed and gait extensions are evaluated separately from the primary benchmark.

### 1.1 Simulation environment and mission design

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

![Demonstration terrain and route](results/final_research_figures/demo_map.png)

### 1.2 Terrain-aware global planning

The terrain representation stores height, slope, local height discontinuity, roughness, obstacle occupancy, distance to obstacles and friction. The planner searches a discretized traversable map using accumulated transition costs. A generic Bellman recurrence is $J(s)=\min_{s'\in N(s)}[c(s,s')+J(s')]$. Costs favor short, smooth, traversable paths and penalize proximity to obstacles. The original terrain-cost configuration uses distance, height, slope, obstacle and friction weights 1, 6, 3, 1.5 and 1 respectively; obstacle decay length 0.50 m; maximum slope 0.45 and maximum step-up 0.15 m. Obstacle inflation and boundary clearance prevent planning through geometrically infeasible regions. The optimized variant reduces obstacle cost weight to 0.75 and decay length to 0.30 m; this changes the soft preference, not a guarantee of collision-free motion. The planner outputs waypoints for the trajectory tracker.

### 1.3 Predictive navigation and MRAC

MPC tracks the planned route using a simplified body-motion model and a finite-horizon optimization. Its objective balances state tracking, command effort and command changes subject to motion and obstacle constraints. A conceptual objective is $\sum_k (\|x_k-x_k^{ref}\|_Q^2+\|u_k\|_R^2+\|\Delta u_k\|_S^2)$. This is a schematic formulation, not a transcription of every solver term. Rectangular obstacles are represented by covering circles for local constraints. The optimizer is repeatedly solved using measured state, and only the current command is applied.

MRAC adapts the three body velocity channels (forward, lateral, yaw) independently. For a surrogate scalar plant $\dot x=ax+bu$, reference model $\dot x_m=a_m x_m+b_m r$, and error $e=x-x_m$, the command is $u=k_x x+k_r r$. The nominal gradient adaptation is $\dot k_x=-\gamma_x\operatorname{sgn}(b)xe$ and $\dot k_r=-\gamma_r\operatorname{sgn}(b)re$. Practical implementation adds dead-zone, leakage, gain projection and command clipping. The nominal reference model uses $a_m=-3$, $b_m=3$. The ideal scalar Lyapunov argument does not establish global stability of the complete nonlinear robot.

### 1.4 Trot gait, inverse kinematics and joint control

Diagonal legs share phase offsets [0, 0.5, 0.5, 0]. The stance phase moves the feet relative to the body; the swing phase uses a smooth cycloidal trajectory and terrain-aware touchdown height. Raibert-style placement combines desired velocity and measured velocity error, with gain 0.12 and horizontal step clipping at 0.14 m. Roll/pitch feedback, filtered foot velocity, early contact handling and bounded ground search improve robustness. IK converts foot targets to joint targets; PD feedback applies joint torques using position and velocity errors. The conceptual law is $\tau=K_p(q_d-q)+K_d(\dot q_d-\dot q)$, subject to actuator limits.

### 1.5 Residual A2C and training objective

The policy does not replace the gait. Its three bounded outputs modify frequency, swing height and body height. With filtered residual $a_f$, the nominal parameters become $f=f_0+0.20a_{f,1}$, $h_s=0.10+0.015a_{f,2}$ and $h_b=0.27+0.010a_{f,3}$ in SI units. The final optional gait scheduler changes $f_0$ according to speed.

The actor predicts a Gaussian action distribution and the critic estimates state value. The temporal-difference residual is $\delta_t=r_t+\gamma V(s_{t+1})-V(s_t)$ and GAE combines discounted TD residuals using $\gamma\lambda$. Actor loss is the negative advantage-weighted log probability, critic loss is value regression, and entropy regularization encourages exploration. Running observation normalization is retained for evaluation. The training code defaults include learning rate 0.0005, discount 0.99, GAE lambda 0.95, entropy coefficient 0.001 and value coefficient 0.5; these are code defaults, not a recovered exact historical invocation.

| Reward component | Weight in available reward source |
|---|---:|
| Exponential planar velocity tracking | 1.0 |
| Exponential yaw tracking | 0.5 |
| Vertical velocity squared | -2.0 |
| Roll/pitch angular velocity squared | -0.05 |
| Roll/pitch orientation squared | -2.0 |
| Squared torque | -0.00001 |
| Action change squared | -0.05 |
| Body height error squared | -5.0 |
| Slip | -0.2 |
| Alive bonus | 0.2 |
| Termination penalty | -5.0 |

Tracking exponential denominator is 0.25. Training randomizes physics and applies random pushes; curriculum difficulty increases during training. Training command range is forward 0–0.35 m/s, lateral ±0.10 m/s and yaw ±0.40 rad/s. Faster navigation is therefore partly outside the training command distribution.

### 1.6 Stability-aware adaptive residual and safety supervision

The controller measures maximum absolute roll/pitch angle, maximum absolute roll/pitch angular rate, lateral velocity tracking error and duration of low foot support. Define normalized tilt and rate risks by clipping linear ramps over 8–15 degrees and 40–100 degrees/s respectively. Corroboration is the maximum of rate risk, lateral error divided by 0.25 m/s (clipped), and low-support duration divided by 0.12 s (clipped). Instantaneous risk is the maximum of tilt risk and half the product of tilt risk and corroboration plus half the rate risk. Risk has a fast attack and exponential release with time constant 0.5 s.

Residual gain is $g=0.25+0.25R$ for risk $R\in[0,1]$. The filtered action uses an exponential moving average with alpha 0.2. The safety supervisor scales forward command by $1-0.5R$ and lateral/yaw commands by $1-0.8R$ before command smoothing. These mechanisms are optional and independently switchable for ablations. They are heuristic stability measures, not formal safety certificates.

### 1.7 Terrain-aware speed and adaptive gait extensions

The optimized navigation mode raises reference speed from 0.30 to 0.38 m/s and maximum forward command from 0.35 to 0.45 m/s. Fast mode anticipates roughness, height edges, slope, friction, obstacle clearance, upcoming curvature and heading mismatch. The final V2 scheduler samples a corridor along the route from -0.25 to +0.60 m, using a 0.05 m sampling interval and ±0.20 m lateral offsets. Nominal limits are 0.55 m/s on flat terrain, 0.48 on rough terrain, 0.43 on stones, 0.38 on stairs and 0.35 for sharp turns; overlapping constraints select the lower limit. A braking envelope with nominal deceleration 0.35 m/s² anticipates upcoming restrictions.

The final gait extension schedules base frequency from 2 Hz at speeds up to 0.30 m/s to 2.2 Hz at 0.40, 2.4 Hz at 0.50 and 2.6 Hz at 0.60, with 0.25 s smoothing. Learned residuals remain active. This reduces attitude excursions in the final demo but increases energy consumption. No claim of optimal speed or energy is made.

## 2. Team Members

**Group Number:** group-14

The team lead reports the largest implementation responsibility. The following lead-focused responsibility allocation preserves the specialist roles of the other five members; confirm detailed individual attribution against team records before submission.

| Sl. No. | Roll No. | Name | GitHub Username | Contribution allocation |
|:---:|---|---|---|---|
| 1 | 24AI10037 | **Metla Gowtham Venkata Mahesh (Team Lead)** | TBD | **Lead implementation and system architecture**, A2C and CUDA training, end-to-end controller integration, residual filtering, stability and speed/gait improvements, debugging, comparative evaluation and repository coordination |
| 2 | 24AI10019 | Bokka Navadee Pavan | TBD | MRAC, stability-risk estimation, adaptive residual gain and safety supervision |
| 3 | 24AI10041 | Pareddi Sai Dinesh Reddy | TBD | Trot gait, IK, PD, adaptive gait and system integration |
| 4 | 24AI10038 | Mohammad Asad ur Rahman Nisar | TBD | MPC, trajectory tracking and navigation optimization |
| 5 | 24AI10008 | Gande Rani | TBD | DP planning, terrain costs and adaptive speed scheduling |
| 6 | 24AI10018 | Hansini Arangi | TBD | Simulation, terrain, benchmarking, data analysis and visualization |

### Proposed individual four-week responsibility matrix

| Member | Week 1 | Week 2 | Week 3 | Week 4 |
|---|---|---|---|---|
| **Metla Gowtham Venkata Mahesh (Team Lead)** | Overall architecture, implementation coordination, RL environment, reward and A2C architecture | End-to-end integration, locomotion debugging, CUDA training, normalization and curriculum | Fresh observations, residual filtering, fixed-gain failure investigation, adaptive control integration and benchmark coordination | Speed/gait integration, final validation, research analysis, technical documentation and repository coordination |
| Bokka Navadee Pavan | MRAC reference model and adaptation | MRAC/MPC integration and disturbance response | Risk estimator, gain scheduling and safety supervisor | Recovery and stability analysis |
| Pareddi Sai Dinesh Reddy | Trot, IK and PD | Gait integration and attitude stabilization | Contact/fall analysis and gait smoothing | Adaptive gait and final integration |
| Mohammad Asad ur Rahman Nisar | MPC model, costs and constraints | Waypoint tracking and command constraints | Tracking and solver performance | Adaptive speed integration and navigation evaluation |
| Gande Rani | Terrain costs and DP planner | Path feasibility and clearance | Boundary fixes and obstacle avoidance | Terrain-aware velocity scheduler |
| Hansini Arangi | MuJoCo, Go1 and basic terrain | Challenge scenarios and disturbances | Multi-seed benchmark and metric collection | Graphs, telemetry and demo recordings |

The lead role spans the full implementation pipeline, while the five specialist roles focus on their respective modules. All six roles include implementation, testing and documentation. This allocation must be reconciled with actual commits and team records before it is represented as completed individual work.

## 3. Weekly Progress

The following is a retrospective project-phase summary, not a verified contemporaneous weekly log. Confirm dates and actual member work using the team's records and commits.

### Week 1 — Foundations (retrospective)
- **Goals:** Establish simulation and individual controller modules.
- **Work done:** Go1/MuJoCo environment, terrain maps, DP planner, MPC and MRAC foundations, trot/IK/PD and RL environment design.
- **Challenges:** Coordinating terrain geometry, robot kinematics and stable locomotion. Early integrated runs suffered large attitude excursions and falls; roll/pitch feedback, smooth swing trajectories, bounded ground search and filtered foot velocity improved robustness.
- **Next steps:** Integrate navigation and train the residual policy.

### Week 2 — Integration and training (retrospective)
- **Goals:** Integrate the navigation stack and train A2C.
- **Work done:** Waypoint tracking, obstacle constraints, adaptive velocity control, rough-terrain scenarios, gait stabilization, curriculum learning and GPU training.
- **Challenges:** Early falls, attitude oscillations and training throughput. Boundary-aware planning and gait smoothing enabled a successful seed-0 classical mission: 12.737 m in 45.76 s, roll 7.46°, pitch 5.32°, zero recorded falls or collisions. CUDA training completed 1,536,000 steps in 81.63 minutes.
- **Next steps:** Evaluate residual policies and disturbance recovery.

### Week 3 — Failure diagnosis and ablation (retrospective)
- **Goals:** Improve stability and compare controller variants.
- **Work done:** Boundary clearance improvements, fresh policy observations, residual filtering, adaptive gain scheduling, safety supervision and 60-run benchmark.
- **Challenges:** Fixed gain 0.25 fell at 16 s on seed 6, after recovering from the push at 6 s. Roll reached -62.66°. Reduced foot support and lateral tracking mismatch motivated risk-based gain scheduling. The proposed controller completed 10/10 runs with mean recovery 1.668 s versus 3.188 s for classical navigation.
- **Next steps:** Optimize speed and gait while preserving the benchmark configuration.

### Week 4 — Speed and gait optimization (retrospective)
- **Goals:** Improve the final demonstration and prepare results.
- **Work done:** Terrain-aware speed scheduling, adaptive gait frequency, demonstration scenario, comparative plots and live telemetry video.
- **Challenges:** Fast V1 was slower than the optimized demo (49.52 vs 45.46 s). V2 reduced time to 42.62 s but increased roll/pitch to 11.86°/7.93°. Adaptive gait reduced these to 6.91°/4.21° at 42.44 s, with energy increasing to 8221.28 J. Generated 27 plots and five selected simulation videos.
- **Next steps:** Finalize README, slides and team recording.

### Week 5 — Verification, independent review and submission (30 November onward)
- **Goals:** Complete submission packaging if a fifth reporting week is required.
- **Work done:** On 30 November, 12/12 tests passed in 58.97 s, dependency check found no broken requirements, copied repository self-check passed, and eight import/cleanup commits were successfully pushed. The import commits do not establish historical individual authorship.
- **Additional work:** An independent static review identified missing residual controls, narrow disturbance coverage, obsolete template files and insufficient statistical evidence. Added a frozen-checkpoint robustness experiment (20 runs), paired statistical analysis, eight plots, five adaptive-controller tests and an eleventh technical chapter. Removed 11 obsolete template/duplicate files, configured GitHub Actions CI and pushed the final additions in commit `493b47e`. All five new tests passed in 7.10 s.
- **Challenges:** The learned controller showed promising mean recovery improvements but confidence intervals included zero. Preserve these limitations, keep the recorded presentation within seven minutes and verify repository links.
- **Final status:** Technical implementation and experimental evaluation complete; presentation recording and upload pending confirmation. Revised deadline: 4 December 2026.

## 4. Results

### Training Curves

![A2C mean episodic return](results/final_research_figures/11_training_mean_return.png)

| Training metric | Recorded value |
|---|---:|
| Updates | 1,500 |
| Environment steps | 1,536,000 |
| Completed episodes | 3,840 |
| GPU | NVIDIA RTX 4050 Laptop GPU |
| Training duration | 81.63 min |
| Final logged mean return | 627.246 |
| Final logged fall rate | 0% |
| Final logged curriculum difficulty | 1.0 |

The return curve is broadly flat to slightly declining as curriculum difficulty increases. The training log establishes that optimization ran, but does not independently establish policy improvement; the low fall rate also limits the evidence of learning from failures. The held-out residual comparison below provides a separate behavioral check.

Additional plots: [Value loss](results/final_research_figures/12_training_value_loss.png), [entropy](results/final_research_figures/13_training_entropy.png), [fall rate](results/final_research_figures/14_training_fall_rate.png), [curriculum](results/final_research_figures/15_training_difficulty.png).

### Simulation Videos

| Description | Video |
|---|---|
| Fixed residual gain 0.25 — failure on seed 6 | [Watch](media/videos/01_fixed_gain_025_failure.mp4) |
| Fixed residual gain 0.50 — success on seed 6 | [Watch](media/videos/02_fixed_gain_050_success.mp4) |
| Optimized adaptive residual + safety — seed 6 | [Watch](media/videos/03_optimized_adaptive_controller.mp4) |
| Optimized demonstration before adaptive gait | [Watch](media/videos/04_extended_obstacle_demo.mp4) |
| Final autonomous mission with telemetry | [Watch](media/videos/05_final_annotated_demo.mp4) |

The first two clips compare fixed gains under the same seed. The third uses optimized navigation settings and is not a matched baseline. The last two show the demonstration scenario before and after speed/gait extensions. These are simulation clips, not the final narrated team presentation.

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

![Recovery comparison](results/final_research_figures/02_recovery_time.png)

![Success comparison](results/final_research_figures/01_success.png)

[Raw benchmark runs](results/final_research_figures/benchmark_runs.csv) · [Summary statistics](results/final_research_figures/benchmark_summary.csv) · [Successful-run energy summary](results/final_research_figures/successful_only_summary.csv)

### Held-out robustness and residual ablation — 20 additional trials

To address the narrow development benchmark, we evaluated the frozen checkpoint on five previously unused benchmark seeds and varied the external push direction and magnitude. Each condition was evaluated with four controllers, without retraining. The original terrain family is retained; this is not validation on entirely new terrain families.

| Terrain seed | Push X (N) | Push Y (N) |
|---:|---:|---:|
| 20 | 0 | -25 |
| 21 | 0 | 25 |
| 22 | 0 | -35 |
| 23 | -25 | 0 |
| 24 | 25 | 0 |

All pushes start at 6 s and last 0.2 s. Reference speed is 0.30 m/s, maximum forward command 0.35 m/s, residual alpha 0.2, and adaptive gain range 0.25–0.50. MRAC remains enabled. The protocol records the checkpoint SHA-256 digest and random policy seed rule.

| Controller | Residual | Safety supervisor |
|---|---|---|
| Classical | None (zero residual) | Off |
| Safety only | None (zero residual) | On |
| Random residual | IID uniform actions in [-1,1], adaptive gain and filtering | On |
| Learned residual | Frozen A2C checkpoint, adaptive gain and filtering | On |

| Controller | Success | Recovery mean (s) | Median (s) | SD (s) | Mean max roll (°) | Mean max pitch (°) |
|---|---:|---:|---:|---:|---:|---:|
| Classical | 5/5 | 1.984 | 1.480 | 0.959 | 9.51 | 4.88 |
| Safety Only | 5/5 | 1.796 | 1.280 | 1.406 | 8.51 | 5.04 |
| Random Residual | 5/5 | 2.292 | 2.020 | 1.065 | 9.79 | 5.39 |
| Learned Residual | 5/5 | 1.440 | 1.380 | 0.447 | 9.53 | 5.72 |

All 20 missions succeeded with zero recorded falls and collisions. Learned A2C achieved the lowest mean recovery time: 37.17% lower than random residual, 27.42% lower than classical and 19.82% lower than safety only. These are descriptive comparisons, not proof of superiority. Safety only had a lower median recovery time than learned A2C and lower mean maximum roll; classical had lower mean maximum pitch.

![Held-out recovery comparison](results/robustness_ablation/recovery_time.png)

![Paired recovery by condition](results/robustness_ablation/paired_recovery.png)

#### Paired statistical inference

Positive differences favor the learned/proposed controller. Confidence intervals are unadjusted 95% paired t intervals; paired t and Wilcoxon tests are exploratory.

| Dataset | Comparator | Pairs | Mean improvement (s) | 95% CI (s) | Paired t p | Wilcoxon p | Wins |
|---|---|---:|---:|---|---:|---:|---:|
| held-out | classical | 5 | 0.544 | [-0.251, 1.339] | 0.1303 | 0.3125 | 3/5 |
| held-out | safety_only | 5 | 0.356 | [-0.883, 1.595] | 0.4696 | 0.6250 | 1/5 |
| held-out | random_residual | 5 | 0.852 | [-0.166, 1.870] | 0.0808 | 0.1250 | 4/5 |
| development | Classical | 10 | 1.520 | [-0.676, 3.716] | 0.1519 | 0.1055 | 7/10 |

None of these comparisons reaches p < 0.05, and every interval includes zero. The learned residual beats the random residual in four of five conditions, but beats safety only in just one of five. The original development mean reduction is influenced by slow classical recovery trials. These results support further investigation rather than a statistically established learned-policy advantage. The random control is not amplitude matched, terrain and push vary jointly, and only one training checkpoint is tested.

<details>
<summary>Additional held-out performance figures</summary>

![max_roll_deg](results/robustness_ablation/max_roll_deg.png)

![max_pitch_deg](results/robustness_ablation/max_pitch_deg.png)

![energy_J](results/robustness_ablation/energy_J.png)

![slip](results/robustness_ablation/slip.png)

![traj_rmse](results/robustness_ablation/traj_rmse.png)

![vel_rmse](results/robustness_ablation/vel_rmse.png)

</details>

**Evidence:** [Protocol](results/robustness_ablation/protocol.json) · [Raw runs](results/robustness_ablation/runs.csv) · [Summary](results/robustness_ablation/summary.csv) · [Paired statistics](results/robustness_ablation/paired_statistics.csv) · [Technical chapter](docs/11_heldout_robustness.md).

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

![Mission time](results/final_research_figures/18_demo_time.png)

![Roll comparison](results/final_research_figures/20_demo_max_roll_deg.png)

![Energy trade-off](results/final_research_figures/22_demo_energy_J.png)

[Demo comparison data](results/final_research_figures/demo_comparison.csv)

### Discussion

A learned residual is not automatically stabilizing: the fixed 0.25 configuration fell on one seed. Stability-aware adaptation and safety supervision improved mean disturbance recovery in the tested benchmark. The initial fast scheduler was overly conservative; subsequent speed scheduling improved mission time, and adaptive gait improved attitude stability at an energy cost.

Limitations: simulation only; terrain and obstacle information is supplied by the simulator, not onboard perception. The original benchmark seeds were used during development. The additional five held-out conditions extend disturbance coverage within the same terrain family, but broad independent generalization and statistical significance remain unestablished. The latest speed/gait experiments use a single seed and are separate from the 60-run benchmark. Repeated video recordings are not independent trials. Future work includes larger factorial disturbance sweeps, new terrain families, multiple training seeds, amplitude-matched residual controls, energy-aware gait optimization, perception integration and hardware validation.

### Verification and regression tests

| Suite | Passed |
|---|---:|
| Kinematics | 3/3 |
| Motion learning | 3/3 |
| MPC | 1/1 |
| MRAC | 2/2 |
| Planning | 3/3 |
| Adaptive residual and random baseline | 5/5 (separate run) |
| Total defined tests | 17 (passed in separate suites) |

Verified on Windows with Python 3.14.7 and pytest 9.2.0. Self-check: FK 0.00 mm (display precision), IK 3.33e-16 rad, Jacobian 1.72e-11, terrain discrepancy 0.2 mm, no trunk contact during standing and walking. Dependency check passed. The copied repository passed self-check; a fresh installation on another machine is not verified. The five new tests cover nominal gain/scaling, high-risk response and release, disabled safety, invalid gain bounds and random residual reproducibility/bounds. They passed in 7.10 s. All 17 regression tests passed together in 19.17 seconds on 30 November 2026. GitHub Actions CI is configured in [ci.yml](.github/workflows/ci.yml) for dependency installation, file checks, syntax validation, pytest, simulation self-check and test report upload; all five GitHub Actions workflow runs passed, including commit bd53a14.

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

### Exploratory optimization on original terrain

| Seed | Time (s) | Distance (m) | Energy (J) | Recovery (s) | Max roll (°) |
|---|---:|---:|---:|---:|---:|
| 0 | 34.54 | 12.244 | 6158.83 | 3.66 | 6.58 |
| 6 | 33.68 | 11.783 | 5908.99 | 0.60 | 11.10 |

Both succeeded with no recorded falls or collisions. These changed-speed runs are separate from the primary benchmark and the longer staggered-obstacle demonstration.

### Failure analysis and design decisions

On seed 6, fixed gain 0.25 fell at 16 s, well after the push at 6 s. Roll grew from -13.18 degrees at 15.2 s to -62.66 degrees at 16 s. The final half-second showed reduced foot support (mean 1.58 contacts versus 2.50 for the successful fixed gain 0.50 run) and a lateral tracking mismatch. These observations motivate stability-aware modulation; they do not prove a single causal mechanism. Fast V1 was too conservative (49.52 s versus 45.46 s for the optimized demo). V2 improved mission time to 42.62 s but increased maximum roll to 11.86 degrees. Adaptive gait reduced roll to 6.91 degrees and pitch to 4.21 degrees, with energy rising from 7621.09 J to 8221.28 J. The final choice prioritizes stability and demonstration quality over minimum energy.

### Figure gallery and interpretation

<details>
<summary>03 roll</summary>

![03_roll](results/final_research_figures/03_roll.png)

</details>

<details>
<summary>04 pitch</summary>

![04_pitch](results/final_research_figures/04_pitch.png)

</details>

<details>
<summary>05 vel rmse</summary>

![05_vel_rmse](results/final_research_figures/05_vel_rmse.png)

</details>

<details>
<summary>06 traj rmse</summary>

![06_traj_rmse](results/final_research_figures/06_traj_rmse.png)

</details>

<details>
<summary>07 slip</summary>

![07_slip](results/final_research_figures/07_slip.png)

</details>

<details>
<summary>08 energy J</summary>

![08_energy_J](results/final_research_figures/08_energy_J.png)

</details>

<details>
<summary>09 cot</summary>

![09_cot](results/final_research_figures/09_cot.png)

</details>

<details>
<summary>10 seed recovery</summary>

![10_seed_recovery](results/final_research_figures/10_seed_recovery.png)

</details>

<details>
<summary>12 training value loss</summary>

![12_training_value_loss](results/final_research_figures/12_training_value_loss.png)

</details>

<details>
<summary>13 training entropy</summary>

![13_training_entropy](results/final_research_figures/13_training_entropy.png)

</details>

<details>
<summary>14 training fall rate</summary>

![14_training_fall_rate](results/final_research_figures/14_training_fall_rate.png)

</details>

<details>
<summary>15 training difficulty</summary>

![15_training_difficulty](results/final_research_figures/15_training_difficulty.png)

</details>

<details>
<summary>18 demo time</summary>

![18_demo_time](results/final_research_figures/18_demo_time.png)

</details>

<details>
<summary>19 demo average speed</summary>

![19_demo_average_speed](results/final_research_figures/19_demo_average_speed.png)

</details>

<details>
<summary>20 demo max roll deg</summary>

![20_demo_max_roll_deg](results/final_research_figures/20_demo_max_roll_deg.png)

</details>

<details>
<summary>21 demo max pitch deg</summary>

![21_demo_max_pitch_deg](results/final_research_figures/21_demo_max_pitch_deg.png)

</details>

<details>
<summary>22 demo energy J</summary>

![22_demo_energy_J](results/final_research_figures/22_demo_energy_J.png)

</details>

<details>
<summary>23 demo cot</summary>

![23_demo_cot](results/final_research_figures/23_demo_cot.png)

</details>

<details>
<summary>24 demo recovery time</summary>

![24_demo_recovery_time](results/final_research_figures/24_demo_recovery_time.png)

</details>

<details>
<summary>25 demo vel rmse</summary>

![25_demo_vel_rmse](results/final_research_figures/25_demo_vel_rmse.png)

</details>

<details>
<summary>26 demo traj rmse</summary>

![26_demo_traj_rmse](results/final_research_figures/26_demo_traj_rmse.png)

</details>

<details>
<summary>27 demo slip</summary>

![27_demo_slip](results/final_research_figures/27_demo_slip.png)

</details>

<details>
<summary>demo velocity</summary>

![demo_velocity](results/final_research_figures/demo_velocity.png)

</details>

### Data provenance

The original final archive contains 85 recorded experiment entries, including development trials and a repeated presentation run. The primary benchmark selects one run per configuration and seed (60 total). The speed/gait comparison selects four demonstration configurations on seed 6, excluding the repeated presentation recording. Raw records and processed tables should be retained alongside the plots. Fast V1 and V2 have identical CLI flags and are distinguished by their recorded durations and development history. The additional 20 held-out runs are stored separately and are not pooled with the development benchmark for statistical inference.

## 5. How to Reproduce

### 5.1 Requirements

- OS: Windows (development environment); Linux-compatible setup script available.
- Python: 3.14.7 (verified on Windows).
- GPU: optional for CPU evaluation; CUDA-capable GPU recommended for training.
- Dependencies: NumPy, SciPy, MuJoCo, Gymnasium, PyTorch, CVXPY, OSQP, Matplotlib, pandas, imageio, imageio-ffmpeg and pytest.

### 5.2 Installation

```bash
git clone https://github.com/2026-Robot-Autonomy/group-14-Stability-Aware-Quadruped-Navigation.git
cd group-14-Stability-Aware-Quadruped-Navigation
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Linux/macOS shell activation: `source .venv/bin/activate`. Install dependencies with the same pip command. For CUDA training, install a compatible CUDA-enabled PyTorch build and verify `torch.cuda.is_available()`.

Fetch the Go1 assets using `bash setup_assets.sh` (Git Bash on Windows), or manually copy the `unitree_go1` directory from MuJoCo Menagerie into `assets/unitree_go1`. Then run:

```bash
python -m scripts.self_check
python -m pytest tests
```

### 5.3 Training

```bash
python -m reinforcement_learning.train_a2c --num-envs 8 --n-steps 128 --updates 1500 --device cuda --out a2c_go1_cuda.pt
```

This example matches the recorded total rollout size (1,024 steps per update); confirm the original environment-count/rollout-length combination and other training flags against the actual training command before claiming exact reproduction. Use `--device cpu` for CPU training. Training writes checkpoints and CSV logs to `results/logs/`.

### 5.4 Evaluation / Visualise a Trained Policy

Classical baseline:

```bash
python -m experiments.final_challenge --no-policy --seed 6 --no-video
```

Proposed benchmark controller:

```bash
python -m experiments.final_challenge --adaptive-rl --safety-supervisor --residual-alpha 0.2 --policy results/logs/a2c_go1_cuda.pt --seed 6 --no-video
```

Final telemetry-enabled demonstration:

```bash
python -m experiments.final_challenge --demo --optimized --fast --adaptive-gait --adaptive-rl --safety-supervisor --presentation --residual-alpha 0.2 --policy results/logs/a2c_go1_cuda.pt --seed 6
```

Run `python -m experiments.final_challenge --help` for additional options. The final command requires the latest adaptive speed, gait and presentation patches. Fast V1/V2 were development versions and cannot be assumed reproducible using the same current source.

### 5.5 Pretrained Models

Uploaded checkpoint: `results/logs/a2c_go1_cuda.pt`. The checkpoint (214,683 bytes) and training CSV were included in the successful push on 30 November. No retraining is needed for evaluation.

### 5.6 Reproduce the six benchmark configurations

Use the same checkpoint and seed for all learned variants. The following PowerShell loop runs the six configurations for seeds 0–9. It is provided for reproducibility, not as a request to repeat completed experiments.

```powershell
$policy = "results/logs/a2c_go1_cuda.pt"
foreach ($seed in 0..9) {
    python -m experiments.final_challenge --no-policy --seed $seed --no-video
    python -m experiments.final_challenge --policy $policy --residual-gain 0.25 --residual-alpha 0.2 --seed $seed --no-video
    python -m experiments.final_challenge --policy $policy --residual-gain 0.5 --residual-alpha 0.2 --seed $seed --no-video
    python -m experiments.final_challenge --policy $policy --residual-gain 0.5 --residual-alpha 0.2 --safety-supervisor --seed $seed --no-video
    python -m experiments.final_challenge --policy $policy --adaptive-rl --residual-alpha 0.2 --seed $seed --no-video
    python -m experiments.final_challenge --policy $policy --adaptive-rl --safety-supervisor --residual-alpha 0.2 --seed $seed --no-video
}
```

Confirm flags using `--help` on the final checkout. Keep benchmark runs free of `--demo`, `--optimized`, `--fast` and `--adaptive-gait` to preserve the primary comparison. The final development folder passed 12 tests on 30 November; the copied repository passed self-check.

### 5.7 Reproduce the held-out robustness experiment

```bash
python -m experiments.robustness_ablation --smoke --out results/robustness_smoke
python -m experiments.robustness_ablation --out results/robustness_reproduction
```

The first command evaluates four controllers on seed 20; the second evaluates all 20 combinations. Use a new output directory to avoid resuming existing runs. The script records CSV results, protocol metadata and local NPZ telemetry. Published statistical tables and plots are supplied separately. No GPU retraining is required.

## 6. Repository Structure

```text
.
├── .github/workflows/ci.yml    # Automated verification workflow
├── README.md
├── requirements-lock.txt       # Frozen development dependencies
├── requirements.txt
├── config.py
├── setup_assets.sh
├── assets/                     # Go1 robot assets
├── simulation/                 # MuJoCo, terrain, obstacles and scenarios
├── planning/                   # DP, terrain costs and heightmaps
├── predictive_control/         # MPC and path tracking
├── adaptive_control/           # MRAC and adaptive control tools
├── reinforcement_learning/     # A2C, environment and reward
├── locomotion/                 # Trot gait, IK and PD
├── integration/                # Navigation stack and adaptive mechanisms
├── motion_learning/            # Additional modules; not part of reported benchmark
├── experiments/                # Evaluation, metrics and visualization
├── docs/                       # Eleven technical chapters
├── scripts/                    # Setup and self-check utilities
├── tests/                      # Unit tests
├── results/
│   ├── logs/                   # Checkpoints and experiment logs
│   ├── final_research_figures/  # Original plots and CSV evidence
│   └── robustness_ablation/     # Held-out protocol, runs, statistics and plots
└── media/
    ├── videos/                 # Selected simulation clips
    └── PPT/                    # Final slides and narrated presentation
```

### Module-level implementation guide

| Module | Main files / responsibility |
|---|---|
| Simulation | `mujoco_env.py`, `terrain_generator.py`, `obstacle_generator.py`, `scenarios.py`, `robot_state.py`, `contact_sensor.py` |
| Planning | `dynamic_programming.py`, `terrain_cost.py`, `heightmap.py`, `foothold_planner.py` |
| Predictive control | `mpc.py`, `robot_model.py`, `trajectory_tracker.py` |
| Adaptive control | `mrac.py`, `lyapunov.py`, `disturbance.py` |
| Locomotion | `trot_gait.py`, `controller.py`, `inverse_kinematics.py`, `forward_kinematics.py`, `jacobian.py`, `pd_controller.py` |
| RL | `go1_env.py`, `actor_critic.py`, `reward.py`, `domain_randomization.py`, `train_a2c.py` |
| Integration | `nav_stack.py`, `adaptive_residual.py`, `adaptive_speed.py` |
| Experiments | `final_challenge.py`, `common.py`, `metrics.py`, `visualization.py`, `presentation_video.py`, `robustness_ablation.py` |
| Auxiliary motion learning | `gmm.py`, `gmr.py`, `mle.py`, `seds.py`, `demonstrations.py`; not part of the reported final controller benchmark |

### Technical documentation

See the [documentation index](docs/README.md) for the original ten chapters covering environment, planning, predictive control, adaptive control, locomotion, A2C, residual safety, speed/gait, evaluation and reproduction. The eleventh chapter covers [held-out robustness and residual ablation](docs/11_heldout_robustness.md). Obsolete course template stubs, unused PPO configuration and duplicate self-check were removed; auxiliary motion-learning modules remain explicitly outside the final benchmark.

### Submission checklist

- [x] Confirm Group 14 and team lead.
- [ ] Confirm GitHub usernames, dates and detailed individual contributions.
- [x] Include selected simulation clips and research figures at the paths linked above.
- [x] Include trained checkpoint and robot assets in the successful push.
- [x] Upload held-out results, statistical analysis and five additional tests.
- [x] Configure automated CI and remove obsolete scaffolding.
- [x] Confirm combined 17-test run and remote CI success.
- [ ] Verify independent fresh-machine reproduction.
- [ ] Upload slides and recorded team presentation to `media/PPT/` (maximum seven minutes); use YouTube and link at the top if video exceeds 100 MB.
- [ ] Verify references, weekly updates and commit history; do not fabricate missing records.

## 7. References & Resources

The following are relevant method and software references. The team should confirm which were actually consulted and add all borrowed code, tutorials and other sources before submission.

### Research Papers

1. V. Mnih et al., "Asynchronous Methods for Deep Reinforcement Learning," ICML, 2016. [Paper](https://arxiv.org/abs/1602.01783) — actor-critic background.
2. J. Schulman et al., "High-Dimensional Continuous Control Using Generalized Advantage Estimation," ICLR, 2016. [Paper](https://arxiv.org/abs/1506.02438) — GAE.
3. E. Todorov, T. Erez and Y. Tassa, "MuJoCo: A Physics Engine for Model-Based Control," IROS, 2012. [DOI](https://doi.org/10.1109/IROS.2012.6386109).


### Additional Quadruped-Control Literature

These references provide related methodological background.

- M. H. Raibert, *Legged Robots That Balance*, MIT Press, 1986.
- J. Di Carlo et al., "Dynamic Locomotion in the MIT Cheetah 3 Through Convex Model-Predictive Control," IROS, 2018.
- J. Hwangbo et al., "Learning Agile and Dynamic Motor Skills for Legged Robots," Science Robotics, 2019.
- N. Rudin et al., "Learning to Walk in Minutes Using Massively Parallel Deep Reinforcement Learning," CoRL, 2021.

### Code Repositories

- [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) — Unitree Go1 model assets, as used by the setup script.
- [MuJoCo](https://github.com/google-deepmind/mujoco) — physics simulation.

### Videos / Tutorials

Add the actual tutorials consulted by the team, if any.

### Other Resources

- [MuJoCo documentation](https://mujoco.readthedocs.io/)
- [PyTorch documentation](https://pytorch.org/docs/stable/index.html)
- [Gymnasium documentation](https://gymnasium.farama.org/)
- [CVXPY documentation](https://www.cvxpy.org/)

## 8. License & Acknowledgements

This project was developed as part of the Robot Autonomy course (2026) at IIT Kharagpur. We acknowledge the course instructors, teaching assistants and the open-source robotics and machine learning communities. Third-party assets and dependencies retain their respective licenses. The team has not specified a license for its own project code; do not assume permission for redistribution.

    
