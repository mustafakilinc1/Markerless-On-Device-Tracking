# ft_018 (s025 student), real fine-tune epoch 4

**Candidate for on-headset testing, not a release.** The Quest 3 student `s025` distilled from `exports/ft_016_epoch1`
(teacher weights sha256 `4c86cf78d06236ba…`) on branch `feat/quest3-students`: 40 synthetic distillation epochs, then the
teacher's 6-epoch runtime-crop real fine-tune with the teacher online. This is the fine-tune epoch with the lowest
full-crop angle error on the real **val** split (selection metric `real_angle_mae_crop_robust`). It has **not** been
scored on the frozen v004 test split and has not passed the release gate. Exported 2026-12-06 at the user's request
so both students can be compared on the Quest 3.

Source: `runs/ft_018/checkpoints/fine_tuned.pth` (EMA weights, identical to `ft_epoch004.pth`), copied here.

| File | sha256 |
|---|---|
| `model.onnx` | `0941939a31064f7def5ebc0f762c2b54483977d09a2c972279d3a3cac0228571` |
| `fine_tuned.pth` (source weights) | `d86db2d4610c9a48ba312c071bdf13496500ccd60f39bb6e3c72bb332a36318b` |

**Size:** widths `[12, 24, 48, 64, 24, 32, 16]`, 150,761 layer parameters, 0.276 GMAC at batch 1
(teacher ft_016_epoch1: 787,441 parameters, 1.962 GMAC). Per-layer counts are in `macs.json`.

**Contract:** the same 5-output contract as the teacher's ONNX (`08fd5c106023dfbe…`): names, order, element types, ranks,
static dimensions and opset all match (`parity.json`: `reference_signature_equal: true`). It is a drop-in replacement for
the teacher, so copy `model.onnx` and `model_provenance.json` together.
- Inputs: `image` (batch, 3, 192, 192) RGB, normalised with mean 0.45 and standard deviation 0.22; `view` (batch, 8).
- Outputs: `heatmaps`, `angle_degrees`, `keypoints_norm`, `presence`, `angle_sigma_degrees`.

**Export parity** (`parity.json`, `scripts/onnx_parity.py`): PASSED. Batch-1 ONNX Runtime 1.28.0 FP32 vs PyTorch on
32 development inputs (real v004_full **val** + synthetic v007 val; never the frozen test split). Max abs diff:
heatmaps 2.3e-06, angle 1.9e-04°, keypoints 2.7e-06, presence 2.1e-06,
sigma 2.7e-05°. This checks the export, not accuracy or Unity runtime compatibility.

## Accuracy (real v004_full val, n=290; `analysis/student_prep/dev_report.md`)

| crop | PCK@5 | angle MAE | bias | p95 | teacher ft_016_epoch1 MAE (p95) |
|---|---|---|---|---|---|
| recorded | 82.4% | 5.17° | +1.09° | 16.7° | 5.16° (14.3°) |
| full | 86.6% | 9.89° | +3.84° | 54.7° | 7.77° (21.0°) |
| tracked1.5 | 66.3% | 5.52° | -2.02° | 23.2° | 5.82° (16.3°) |

Synthetic v007 val (n=102 slice): PCK@5 89.1%, angle MAE 9.36° (teacher 88.3% / 8.56°).
Disagreement with the teacher on real val: 1.41 px / 3.94° (recorded), 2.40 px / 6.55° (full crop).
ft epochs 1-6 full-crop MAE: 10.62, 10.09, 10.17, **9.89**, 10.06, 10.04.

These are raw network metrics, not Unity's fused output. **Speed:** ONNX Runtime CPU, 1 thread, batch 1, on a cluster Xeon
8568Y+ (`analysis/student_prep/bench_batch1.json`): 5.9 ms vs 36.2 ms for the teacher in the same run. Timings vary a
lot between nodes (the teacher measured 21.9 ms on another one), so compare only within a run; Quest 3 timing still has to be
measured on the headset.

## Code
The student architecture (`scripts/model.py` `widths`, `STUDENT_PRESETS`), `scripts/distill_student.py`, the parity, MAC and
benchmark scripts, and `configs/student_distill_s025.json` are on branch `feat/quest3-students`.
