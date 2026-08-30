# Evaluation: synth_012

- Mode: `synth`
- Parent: `none`
- Hypothesis: Clean re-execution of synth_011 (identical config: v004-raw, angle_loss_weight=0.3) after synth_011's job TIMEOUT'd mid-epoch-8 due to a chunk-sizing bug (internal budget didn't account for ~46min staging/setup overhead before train.py's own clock starts). No scientific variable changes from synth_011 — this run exists only to get a real trained/evaluated result at this dataset scale.
- Expected change: Same as synth_011: synthetic val PCK@5 >= 0.85 gate; val_angle_mae_deg converging toward synth_007/009's ~4.2deg range.
- Evaluation protocol: `gate-v001`
- Verdict: **CONTINUE**

## Gates

| Gate | Value | Requirement | Status |
|---|---:|---:|---|
| real_holdout_pck5 | — | — | SKIP |
| synthetic_val_pck5 | 0.953 | >= 0.8500 | PASS |
| min_keypoint_peak | 0.679 | >= 0.1500 | PASS |

## Metrics

| Split | PCK@5 | Peak (minimum keypoint mean) | p90 px |
|---|---:|---:|---:|
| synthetic_val | 95.35% | 0.679 | 3.058 |

## Per-keypoint

| Keypoint | PCK@5 | Mean error px | Mean peak |
|---|---:|---:|---:|
| K0 | 94.86% | 2.902 | 0.679 |
| K1 | 95.61% | 1.993 | 0.749 |
| K2 | 95.58% | 2.373 | 0.729 |

## Decision

Diagnosis: Synthetic gate PASS on v004-raw with angle_loss_weight=0.3 under the corrected group-wise train/val split: synthetic_val_pck5=0.9535 (>= 0.85 gate), min_keypoint_peak=0.6793 (>= 0.15 gate), mean_px_error=2.42px, p90=3.06px. Per-keypoint balanced (K0=94.9%, K1=95.6%, K2=95.6%) -- no single keypoint is the weak link the way hinge historically was. Training converged smoothly over 80 epochs (final train=0.018784) with no oscillation late in the run; val_angle_mae_deg reached 11.1deg on synthetic val by epoch 80 (vs synth_007's 4.2deg on the smaller, pre-group-split v003-500k-calibrated dataset -- not directly comparable since synth_007 predates both the group-wise split fix and this larger/rawer dataset, and a higher number here could reflect either a harder eval protocol or a genuinely harder augmentation range; do not read this as regression without a matched comparison). real_holdout_pck5 correctly SKIP (synthetic-only mode never authorizes shipping on its own).

Next action: Per synthetic-only.md, this result authorizes a real fine-tune iteration, not deployment. Create the next iteration with `python scripts/create_iteration.py ft --parent runs/synth_012/checkpoints/best_pck.pth ...` against datasets/real/v002, carrying angle_loss_weight=0.3 forward, and score it against the frozen real holdout (configs/evaluation_gate.json, real_holdout_pck5 >= 0.90) before drawing any conclusion about real-world accuracy -- especially for the angle output, which this run only validates in the synthetic domain.
