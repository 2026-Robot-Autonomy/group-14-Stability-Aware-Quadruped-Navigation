# Verification and reproduction

Group 14 · Robot Autonomy 2026 · Stability-Aware Quadruped Navigation

## Verified on 30 November 2026
Windows, Python 3.14.7, pytest 9.2.0. `python -m pytest tests -v`: 12 passed in 58.97 s. Kinematics 3, motion learning 3, MPC 1, MRAC 2, planning 3. `python -m scripts.self_check`: FK 0.00 mm (reported precision), IK 3.33e-16 rad, Jacobian 1.72e-11, terrain 0.2 mm, no trunk contact during stand/walk. Final challenge help recognized all current flags. Checkpoint size 214683 bytes. `requirements-lock.txt` generated with pip freeze. The pip check output was not visible; clean installation not independently tested. Lock file may require the matching PyTorch package index.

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

Expected checkpoint: `results/logs/a2c_go1_cuda.pt`. Include this checkpoint in the private repository if permitted and within file-size limits, or provide an accessible download link. Checkpoint availability in the final GitHub repository must be verified.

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

Confirm flags using `--help` on the final checkout. Keep benchmark runs free of `--demo`, `--optimized`, `--fast` and `--adaptive-gait` to preserve the primary comparison. Earlier development recorded 12 passing unit tests; rerun tests on the final checkout before asserting the latest test status.

Run from project root with the active environment. `python -m pip check` should report no broken requirements. Do not rerun the full benchmark merely to verify documentation. Existing unit tests do not independently cover every new optional controller.

[Documentation index](README.md) · [Project README](../README.md)
