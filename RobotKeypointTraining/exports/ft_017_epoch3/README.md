# ft_017 (s050 student), real fine-tune epoch 3

**Candidate for on-headset testing, not a release.** The Quest 3 student `s050` distilled from `exports/ft_016_epoch1`
(teacher weights sha256 `4c86cf78d06236ba…`) on branch `feat/quest3-students`: 40 synthetic distillation epochs, then the
teacher's 6-epoch runtime-crop real fine-tune with the teacher online. This is the fine-tune epoch with the lowest
full-crop angle error on the real **val** split (selection metric `real_angle_mae_crop_robust`). It has **not** been
scored on the frozen v004 test split and has not passed the release gate. Exported 2026-12-06 at the user's request
so both students can be compared on the Quest 3.

Source: `runs/ft_017/checkpoints/fine_tuned.pth` (EMA weights, identical to `ft_epoch003.pth`), copied here.

| File | sha256 |
|---|---|
| `model.onnx` | `b9e25edf82cca72ea8041019e36b6bb3486d94e6b18a1908c59f1f9ab3c8c18f` |
| `fine_tuned.pth` (source weights) | `205e9cd24d55e7f4bc05c41595d940e6854c32488093fadb9f635eb4172a6d7f` |

**Size:** widths `[16, 32, 64, 96, 32, 48, 24]`, 299,377 layer parameters, 0.525 GMAC at batch 1
(teacher ft_016_epoch1: 787,441 parameters, 1.962 GMAC). Per-layer counts are in `macs.json`.

**Contract:** the same 5-output contract as the teacher's ONNX (`08fd5c106023dfbe…`): names, order, element types, ranks,
static dimensions and opset all match (`parity.json`: `reference_signature_equal: true`). It is a drop-in replacement for
the teacher, so copy `model.onnx` and `model_provenance.json` together.
- Inputs: `image` (batch, 3, 192, 192) RGB, normalised with mean 0.45 and standard deviation 0.22; `view` (batch, 8).
- Outputs: `heatmaps`, `angle_degrees`, `keypoints_norm`, `presence`, `angle_sigma_degrees`.

**Export parity** (`parity.json`, `scripts/onnx_parity.py`): PASSED. Batch-1 ONNX Runtime 1.28.0 FP32 vs PyTorch on
32 development inputs (real v004_full **val** + synthetic v007 val; never the frozen test split). Max abs diff:
heatmaps 1.5e-06, angle 1.8e-04°, keypoints 2.7e-06, presence 2.8e-07,
sigma 5.1e-05°. This checks the export, not accuracy or Unity runtime compatibility.

## Accuracy (real v004_full val, n=290; `analysis/student_prep/dev_report.md`)

| crop | PCK@5 | angle MAE | bias | p95 | teacher ft_016_epoch1 MAE (p95) |
|---|---|---|---|---|---|
| recorded | 81.6% | 4.85° | +1.09° | 16.0° | 5.16° (14.3°) |
| full | 87.1% | 8.81° | +2.12° | 30.1° | 7.77° (21.0°) |
| tracked1.5 | 65.0% | 4.42° | +0.29° | 13.9° | 5.82° (16.3°) |

Synthetic v007 val (n=102 slice): PCK@5 88.3%, angle MAE 8.81° (teacher 88.3% / 8.56°).
Disagreement with the teacher on real val: 1.42 px / 3.54° (recorded), 1.99 px / 5.52° (full crop).
ft epochs 1-6 full-crop MAE: 8.98, 9.48, **8.81**, 9.05, 9.77, 9.67.

These are raw network metrics, not Unity's fused output. **Speed:** ONNX Runtime CPU, 1 thread, batch 1, on a cluster Xeon
8568Y+ (`analysis/student_prep/bench_batch1.json`): 10.1 ms vs 36.2 ms for the teacher in the same run. Timings vary a
lot between nodes (the teacher measured 21.9 ms on another one), so compare only within a run; Quest 3 timing still has to be
measured on the headset.

## Code
The student architecture (`scripts/model.py` `widths`, `STUDENT_PRESETS`), `scripts/distill_student.py`, the parity, MAC and
benchmark scripts, and `configs/student_distill_s050.json` are on branch `feat/quest3-students`.
