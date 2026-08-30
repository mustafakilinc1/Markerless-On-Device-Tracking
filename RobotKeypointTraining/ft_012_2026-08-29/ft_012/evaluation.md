# Evaluation: ft_012

- Mode: `ft`
- Parent: `runs/synth_012/checkpoints/best_pck.pth`
- Hypothesis: First fine-tune of the v004-raw synthetic lineage (synth_012, angle-loss-trained, synthetic PCK@5=95.35%), combined with real-v003 (rebuild_real_dataset.py correction of real-v002: fy anisotropic-squash fix, un-mirrored labels, recomputed crop_rect under corrected intrinsics) instead of real-v002 used by every prior ft run (ft_002-ft_011, plateaued 46-55% real holdout PCK@5). This intentionally changes two variables at once per explicit request: synthetic lineage (v003-500k-calibrated -> v004-raw) and real dataset (v002 -> v003 label/intrinsics correction). angle_loss_weight=0.3 carried forward from synth_012/ft_011 so the angle head stays supervised on real BLE hinge_angle_degrees during fine-tuning.
- Expected change: Real holdout PCK@5 improves past the 46-55% plateau seen across ft_002-ft_011 by at least 5 points, since v003 fixes label-geometry bugs (anisotropic fy, stale mirror) that could have been capping real-domain accuracy independent of synthetic data quality
- Evaluation protocol: `gate-v001`
- Verdict: **PASS**

## Gates

| Gate | Value | Requirement | Status |
|---|---:|---:|---|
| real_holdout_pck5 | 0.919 | >= 0.9000 | PASS |
| synthetic_val_pck5 | 0.945 | >= 0.8500 | PASS |
| min_keypoint_peak | 0.800 | >= 0.1500 | PASS |

## Metrics

| Split | PCK@5 | Peak (minimum keypoint mean) | p90 px |
|---|---:|---:|---:|
| synthetic_val | 94.47% | 0.694 | 3.534 |
| real_val | 93.52% | 0.794 | 4.364 |
| real_holdout | 91.94% | 0.800 | 4.422 |

## Per-keypoint

| Keypoint | PCK@5 | Mean error px | Mean peak |
|---|---:|---:|---:|
| K0 | 88.43% | 2.631 | 0.874 |
| K1 | 95.04% | 2.108 | 0.876 |
| K2 | 92.36% | 3.715 | 0.800 |

## Decision

Diagnosis: Gate PASS on all three thresholds: real_holdout_pck5=0.9194 (>=0.90), synthetic_val_pck5=0.9447 (>=0.85), min_keypoint_peak=0.8003 (>=0.15). This is the first fine-tune in the project's history to clear the frozen real-holdout gate -- every prior fine-tune (ft_002 through ft_011) plateaued at 46-55% real_holdout/real_val PCK@5 across three synthetic lineages (v001, v002-100k-calibrated, v003-500k-calibrated) and both angle-loss settings. The two variables changed together in this run were the v004-raw synthetic parent (synth_012) and, critically, real-v003 -- a rebuild_real_dataset.py correction of real-v002 that fixed an anisotropic-fy distortion and a stale vertical label mirror (numerically confirmed: keypoint y-coordinate ordering along the arm flips between v002 and v003 labels). Real_val PCK@5 jumped to 92.1% already at epoch 1/20 and stayed flat (92-94%) for the remaining 19 epochs, indicating the model converged almost immediately once trained against self-consistent labels rather than needing 20 epochs of gradual domain adaptation -- consistent with 'the real-v002 label bug was the actual ceiling', not 'the model finally learned enough'. Checked for and ruled out simpler explanations for the jump before accepting this: (1) degenerate/collapsed real-v003 labels -- position variance is real and higher than v002's, not collapsed; (2) synthetic-holdout pose leakage via v004-raw's empirical-pose-sampling from the full real-v002 label folder -- v003-500k-calibrated used this same mechanism at an even higher rate (100% vs 60%) and still only produced ft_010/ft_011's ~48-55%, so it isn't the differentiator; (3) exported-ONNX angle-head parameter drop at export time is fine_tune.py's documented, intentional heatmap-only export contract (matches ft_011 and every prior ft export), not a bug affecting the keypoint output being scored.

Next action: Per synthetic-plus-real.md, this PASS authorizes promotion -- but promotion is a separate, deliberate step, not automatic. Before promoting: (1) preserve the full ft_012 run directory durably (it's the winning run), (2) create releases/<release-id>/release.json naming this run and its checkpoint/ONNX hashes (source_weights_sha256=8079e23402f0b333, onnx_sha256=e7c0dfe33bcc2927), (3) copy both artifacts/model.onnx and artifacts/model_provenance.json into the Unity project's Assets/Training/checkpoints/, overwriting in place so the Sentis asset GUID stays stable, (4) verify on the actual headset device before considering this deployed -- synthetic/real-holdout PCK does not by itself guarantee on-device behavior, and the known BLE-fusion-freeze issue can look like a broken model when it's actually a fusion/BLE problem. Do not skip the device verification step given how much this run's numbers exceeded every prior iteration.
