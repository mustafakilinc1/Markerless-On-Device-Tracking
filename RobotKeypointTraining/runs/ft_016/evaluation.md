# Evaluation: ft_016

- Mode: `ft`
- Parent: `runs/synth_018/checkpoints/last.pth`
- Hypothesis: Training on the headset's own arc/tracked crops (configs/finetune_v4_runtime_crops.json: p_recrop_runtime 0.3, runtime_tracked_share 0.7, window half 15-70 deg, centre err 10 deg, tracked pad 1.5-2.0) removes ft_015's tracked-crop extension bias (-5.8 deg at -20..0, tracked1.5) to within the 4-deg crop gate, without hurting recorded/full-crop MAE (ft_015 epoch 1 on v004 test: 5.68 / 7.50 deg). Same parent and recipe as ft_015 except the runtime-crop keys (PR #3, a7248b5) and epochs 20 -> 6 (user 2026-11-25: prior fine-tunes selected epoch 1 or 3; epoch-1 LR is identical, later epochs decay faster under the shorter cosine).
- Expected change: tracked1.5 |bias| <= 4 deg in every 20-deg bin with n>=20 (from -5.8 deg at -20..0); recorded/full crop gates still pass; recorded/full angle MAE within ~0.5 deg of ft_015 epoch 1 (5.68 / 7.50 deg)
- Evaluation protocol: `gate-v002`
- Verdict: **BUDGET**

## Gates

| Gate | Value | Requirement | Status |
|---|---:|---:|---|
| real_holdout_pck5 | 0.794 | >= 0.9000 | FAIL |
| synthetic_val_pck5 | 0.854 | >= 0.8500 | PASS |
| min_keypoint_peak | 0.808 | >= 0.1500 | PASS |

## Metrics

| Split | PCK@5 | Peak (minimum keypoint mean) | p90 px |
|---|---:|---:|---:|
| synthetic_val | 85.39% | 0.752 | 7.102 |
| real_val | 82.09% | 0.811 | 6.670 |
| real_holdout | 79.43% | 0.808 | 6.601 |

## Per-keypoint

| Keypoint | PCK@5 | Mean error px | Mean peak |
|---|---:|---:|---:|
| K0 | 73.45% | 4.397 | 0.808 |
| K1 | 84.14% | 3.226 | 0.824 |
| K2 | 80.69% | 3.059 | 0.871 |

## Decision

Diagnosis: Single run (user-set budget of one iteration). Gate failures - frozen: real_holdout_pck5 0.7943 < 0.9 | crop: full: -120..-100 +8.3 (n=105); -80..-60 +5.7 (n=37); -60..-40 +5.3 (n=68); gain 0.893 < 0.9 || tracked1.5: -20..0 -4.5 (n=238) | tracked1.5 failing bins ft_015 -> ft_016: ['-100..-80 -4.4 (n=37)', '-20..0 -5.9 (n=238)'] -> ['-20..0 -4.5 (n=238)'].

Next action: Report to the user; no deploy and no further iteration (single run).
