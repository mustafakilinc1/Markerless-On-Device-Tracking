# ft_015 vs ft_016 (runtime-matched crops, PR #3 a7248b5)

Generated 2026-11-28T03:14:38+00:00 by analysis/ft016_prep/build_report.py.
ft_015 = its epoch-1 checkpoint (selected; run stopped at ep9/20 when the venv was purged).

## Frozen real holdout (evaluate.py, v004_full test, seed 1337)

| model | weights | holdout PCK@5 | holdout angle MAE | angle bias | synth PCK@5 | min peak | frozen gates |
|---|---|---:|---:|---:|---:|---:|---|
| ft_015 (ep1) | af0555830f2f | 0.7897 | 5.68 | -0.15 | 0.8536 | 0.814 | FAIL (real_holdout_pck5 FAIL, synthetic_val_pck5 PASS, min_keypoint_peak PASS) |
| ft_016 | 4c86cf78d062 | 0.7943 | 5.68 | -0.38 | 0.8539 | 0.808 | FAIL (real_holdout_pck5 FAIL, synthetic_val_pck5 PASS, min_keypoint_peak PASS) |

## Crop robustness (val+test, n=580; gate |bias| <= 4 deg per 20-deg bin with n >= 20, gain >= 0.90)

Gated variants: recorded, full, tracked1.5. `arc` is reported with the same rule but is not gated.

| variant | model | PCK@5 | MAE | bias | gain | -120..-100 | -100..-80 | -80..-60 | -60..-40 | -40..-20 | -20..0 | verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| recorded | ft_015 (ep1) | 0.810 | 5.72 | -0.44 | 0.963 | +1.7 | -2.2 | +1.7 | +1.8 | +0.4 | -2.4 | PASS |
| recorded | ft_016 | 0.808 | 5.42 | +0.00 | 0.972 | +2.2 | -1.3 | +2.0 | -0.3 | -0.2 | -0.9 | PASS |
| full | ft_015 (ep1) | 0.850 | 7.36 | +2.60 | 0.918 | +6.4 | +1.4 | +7.7 | +8.8 | +4.7 | -2.3 | FAIL: -120..-100 +6.4 (n=105); -80..-60 +7.7 (n=37); -60..-40 +8.8 (n=68); -40..-20 +4.7 (n=95) |
| full | ft_016 | 0.854 | 7.77 | +1.91 | 0.893 | +8.3 | +2.5 | +5.7 | +5.3 | +3.9 | -3.3 | FAIL: -120..-100 +8.3 (n=105); -80..-60 +5.7 (n=37); -60..-40 +5.3 (n=68); gain 0.893 < 0.9 |
| arc | ft_015 (ep1) | 0.810 | 5.72 | -0.44 | 0.963 | +1.7 | -2.2 | +1.7 | +1.8 | +0.4 | -2.4 | PASS (not gated) |
| arc | ft_016 | 0.808 | 5.42 | +0.00 | 0.972 | +2.2 | -1.3 | +2.0 | -0.3 | -0.2 | -0.9 | PASS (not gated) |
| tracked1.5 | ft_015 (ep1) | 0.616 | 6.01 | -2.71 | 0.941 | +1.3 | -4.4 | -0.8 | -0.6 | -0.7 | -5.9 | FAIL: -100..-80 -4.4 (n=37); -20..0 -5.9 (n=238) |
| tracked1.5 | ft_016 | 0.605 | 5.63 | -1.62 | 0.950 | +1.8 | -3.5 | -0.3 | -1.1 | +1.5 | -4.5 | FAIL: -20..0 -4.5 (n=238) |

Bin sizes (n): -120..-100 105, -100..-80 37, -80..-60 37, -60..-40 68, -40..-20 95, -20..0 238

## Test split only (informational; spec reference ft_015 ep1 recorded/full = 5.68 / 7.50 deg)

| model | recorded MAE | full MAE | arc MAE | tracked1.5 MAE |
|---|---:|---:|---:|---:|
| ft_015 (ep1) | 5.68 | 7.50 | 5.68 | 5.89 |
| ft_016 | 5.68 | 7.76 | 5.68 | 5.45 |

## ft_016 checks

- weights sha256 `4c86cf78d06236bab9ed1b1dd90a102968cc80d95824075b4bd61c8137ce1382`; differs from ft_015: True, from parent: True
- best epoch 1 of 6 (select real_angle_mae_crop_robust = 7.7693)
- ONNX inputs ['image', 'view'], outputs ['heatmaps', 'angle_degrees', 'keypoints_norm', 'presence', 'angle_sigma_degrees']; missing []; re-exported: False
- export fidelity (ORT vs torch): PASS {'heatmaps': 2.205371856689453e-06, 'angle_degrees': 6.866455078125e-05, 'keypoints_norm': 1.5497207641601562e-06, 'presence': 1.9222497940063477e-06, 'angle_sigma_degrees': 6.103515625e-05}
- chunks: 12740313 FAILED|1:0|00:03:14|<node>; 12754512 COMPLETED|0:0|02:52:32|<node>; 12763154 FAILED|1:0|00:05:50|<node>; 12765405 COMPLETED|0:0|02:54:08|<node>; 12769767 FAILED|1:0|00:05:42|<node>; 12776555 RUNNING|0:0|02:58:03|<node>

Per-epoch real-val (fine_tune.py):

| epoch | synth PCK@5 | real PCK@5 | real MAE recorded | real MAE full |
|---:|---:|---:|---:|---:|
| 1 | 0.855 | 0.821 | 5.17 | 7.77 |
| 2 | 0.855 | 0.837 | 5.65 | 8.49 |
| 3 | 0.859 | 0.836 | 5.82 | 8.19 |
| 4 | 0.861 | 0.831 | 5.28 | 8.89 |
| 5 | 0.864 | 0.840 | 6.19 | 7.98 |
| 6 | 0.866 | 0.835 | 5.63 | 7.94 |

## Decision: **BUDGET**

Single run (user-set budget of one iteration). Gate failures - frozen: real_holdout_pck5 0.7943 < 0.9 | crop: full: -120..-100 +8.3 (n=105); -80..-60 +5.7 (n=37); -60..-40 +5.3 (n=68); gain 0.893 < 0.9 || tracked1.5: -20..0 -4.5 (n=238) | tracked1.5 failing bins ft_015 -> ft_016: ['-100..-80 -4.4 (n=37)', '-20..0 -5.9 (n=238)'] -> ['-20..0 -4.5 (n=238)'].
