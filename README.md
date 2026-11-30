# <Project Title> — <RL Algorithm> for Quadruped Locomotion

> **Course:** Robot Autonomy (2026) · **Group:** group-XX
>
> _Replace everything inside `< >` and delete these instruction notes (lines starting with `>` that begin with **📌 Note**) before final submission._

> 📌 **Note:** This is the template repository. Click **Use this template → Create a new repository**, set the **Owner** to `2026-Robot-Autonomy`, name it `group-XX-<short-project-name>`, keep it **Private**, and then give your team (`group-XX`) **Write/Maintain** access under *Settings → Collaborators and teams*.

---

## 1. Project Overview

**One-line summary:** <e.g. Training a Unitree Go1 to walk on rough terrain using PPO in MuJoCo.>

- **Robot:** <Unitree Go1 / A1 / ANYmal / custom URDF>
- **Simulator:** <MuJoCo / PyBullet / Isaac Gym / Isaac Lab / Gazebo>
- **RL Algorithm(s):** <PPO / SAC / TD3 / DDPG / ...>
- **Task:** <walking forward, turning, stair climbing, recovery from push, ...>

### Problem Statement
<What problem are you solving and why is it interesting/hard?>

### Approach
<Briefly describe your method: observation space, action space, reward function, network architecture, training setup.>

| Item | Description |
|---|---|
| Observation space | <joint positions, velocities, base orientation, ...> |
| Action space | <target joint positions / torques, dimension> |
| Reward | <forward velocity + stability − energy − ...> |
| Episode termination | <fall, timeout, ...> |
| Network | <MLP 256-256, activation, ...> |

---

## 2. Team Members

**Group Number:** group-XX

| Sl. No. | Roll No. | Name | GitHub Username | Contribution |
|:---:|---|---|---|---|
| 1 | <24XX10001> | <Full Name> | <@username> | <e.g. Environment setup, reward design> |
| 2 | | | | |
| 3 | | | | |
| 4 | | | | |
| 5 | | | | |

---

## 3. Weekly Progress

> 📌 **Note:** Update this section **every week**. Keep entries short and honest — what worked, what didn't, what's next.

### Week 1 — <dates>
- **Goals:** <e.g. literature survey, simulator setup>
- **Work done:** <...>
- **Challenges:** <...>
- **Next steps:** <...>

### Week 2 — <dates>
- **Goals:**
- **Work done:**
- **Challenges:**
- **Next steps:**

### Week 3 — <dates>
- **Goals:**
- **Work done:**
- **Challenges:**
- **Next steps:**

### Week 4 — <dates>
- **Goals:**
- **Work done:**
- **Challenges:**
- **Next steps:**

### Week 5 — <dates>
- **Goals:**
- **Work done:**
- **Challenges:**
- **Final status:**

---

## 4. Results

### Training Curves
<!-- Save plots in results/plots/ and link them here -->
![Reward curve](results/plots/reward_curve.png)

### Simulation Videos

Short clips (< 20 MB each) are stored in [`media/videos/`](media/videos/). Longer videos are on YouTube.

| Description | Video |
|---|---|
| Random policy (baseline) | [media/videos/random_policy.mp4](media/videos/random_policy.mp4) |
| Trained policy — flat terrain | [media/videos/trained_flat.mp4](media/videos/trained_flat.mp4) |
| Full demo (long) | [YouTube link](https://youtube.com/<your-link>) |

**YouTube channel / playlist:** <https://youtube.com/...>

### Quantitative Results

| Experiment | Algorithm | Avg. Return | Avg. Forward Velocity (m/s) | Success / Fall rate |
|---|---|---|---|---|
| Baseline | | | | |
| Final | | | | |

### Discussion
<What worked? What didn't? What would you do with more time?>

---

## 5. How to Reproduce

### 5.1 Requirements
- OS: <Ubuntu 22.04 / Windows 11 / macOS>
- Python: <3.10>
- GPU: <optional / required, model used>

### 5.2 Installation
```bash
git clone https://github.com/2026-Robot-Autonomy/<your-repo-name>.git
cd <your-repo-name>

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 5.3 Training
```bash
python src/train.py --config configs/train_config.yaml
```

### 5.4 Evaluation / Visualise a Trained Policy
```bash
python src/evaluate.py --checkpoint models/<checkpoint_name> --render
```

### 5.5 Pretrained Models
<Where can someone get your trained weights? (models/ folder if small, or Google Drive / Hugging Face link if large)>

---

## 6. Repository Structure

```
.
├── README.md               # This file — project overview, team, weekly log, results
├── requirements.txt        # Python dependencies
├── configs/                # Hyperparameters and experiment configs (YAML)
├── src/
│   ├── envs/               # Quadruped environment / simulator wrappers
│   ├── agents/             # RL algorithm implementation(s)
│   ├── utils/              # Logging, plotting, helpers
│   ├── train.py            # Training entry point
│   └── evaluate.py         # Evaluation / rendering entry point
├── scripts/                # Helper shell scripts (training runs, video recording)
├── models/                 # Saved checkpoints (small ones only)
├── results/plots/          # Training curves and figures
├── media/
│   ├── videos/             # Short simulation videos (< 20 MB each)
│   └── images/             # Screenshots, diagrams for README
└── docs/                   # Report, presentation slides
```

---

## 7. References & Resources

> 📌 **Note:** List **everything** you used — code you borrowed, tutorials, papers, videos. Using others' work is fine; not citing it is not.

### Research Papers
1. <Authors>, "<Title>," <Venue>, <Year>. [[link]](<url>)
   - e.g. J. Schulman et al., "Proximal Policy Optimization Algorithms," arXiv:1707.06347, 2017. [[link]](https://arxiv.org/abs/1707.06347)

### Code Repositories
1. [<repo-name>](<url>) — <what you used from it>

### Videos / Tutorials
1. [<video title>](<url>) — <what it helped with>

### Other (blogs, docs, datasets, robot models)
1. [<name>](<url>) — <purpose>

---

## 8. License & Acknowledgements
This project was done as part of the Robot Autonomy course (2026). <Add any acknowledgements here.>
