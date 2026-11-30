# Held-out robustness and residual ablation

Twenty trials across five preselected terrain/push combinations, four controllers per condition. All 20 succeeded with zero recorded falls and collisions. No retraining. See [protocol](../results/robustness_ablation/protocol.json) and [raw data](../results/robustness_ablation/runs.csv).

## Recovery results

| Controller | Mean (s) | Median (s) | SD (s) |
|---|---:|---:|---:|
| Classical | 1.984 | 1.480 | 0.959 |
| Safety only | 1.796 | 1.280 | 1.406 |
| Random residual | 2.292 | 2.020 | 1.065 |
| Learned A2C | 1.440 | 1.380 | 0.447 |

![Recovery](../results/robustness_ablation/recovery_time.png)

## Paired inference

Positive differences favor the proposed controller. Intervals are unadjusted 95% paired t intervals; tests are exploratory.

| Dataset | Baseline | Mean difference (s) | 95% CI (s) | Paired t p | Wilcoxon p |
|---|---|---:|---|---:|---:|
| held-out | classical | 0.544 | [-0.251, 1.339] | 0.1303 | 0.3125 |
| held-out | safety_only | 0.356 | [-0.883, 1.595] | 0.4696 | 0.6250 |
| held-out | random_residual | 0.852 | [-0.166, 1.870] | 0.0808 | 0.1250 |
| development | Classical | 1.520 | [-0.676, 3.716] | 0.1519 | 0.1055 |

The learned residual has the lowest mean recovery time in the held-out set, but no comparison reaches p < 0.05. Safety-only has lower mean roll; classical has lower mean pitch. The random baseline is iid uniform, not amplitude matched. Terrain and push vary jointly, and only one trained checkpoint is evaluated. The original 60 development trials remain separate. These results do not establish universal learned-policy superiority or a formal safety guarantee.

## Reproduce

`python -m experiments.robustness_ablation --out results/robustness_reproduction`

The original output directory resumes completed trials. Raw NPZ telemetry is generated locally by the script and is not included in this analysis bundle.
