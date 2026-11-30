# Residual A2C reinforcement learning

Group 14 · Robot Autonomy 2026 · Stability-Aware Quadruped Navigation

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

**Source:** `reinforcement_learning/go1_env.py`, `actor_critic.py`, `reward.py`, `train_a2c.py` (within the same package).

Observation dimension 70; action dimension 3. Separate actor/critic 128×128 ELU networks. Training: 1,500 updates, 1,536,000 steps, 3,840 episodes, 4,897.96 s. Final logged mean return 627.245931. Checkpoint `results/logs/a2c_go1_cuda.pt` (214,683 bytes verified). Exact historical rollout flags remain unconfirmed.

![Training return](../results/final_research_figures/11_training_mean_return.png)

[Documentation index](README.md) · [Project README](../README.md)
