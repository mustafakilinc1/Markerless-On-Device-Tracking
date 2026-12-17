# ft_016 epoch 1 ONNX export

**Not a release.** ft_016 fails the frozen-holdout gate (`real_holdout_pck5` 0.794 < 0.90), so per `releases/README.md` it is
exported here, not promoted to `releases/`. Decision in `runs/ft_016/decision.json`: **BUDGET** (single-iteration budget;
report, no deploy, no further iteration). The decision file was generated mechanically; review before acting.

Exported from `runs/ft_016/checkpoints/fine_tuned.pth`, the best EMA checkpoint (epoch 1 of 6, selected on
`real_angle_mae_crop_robust` = 7.769). Epochs 2–6 did not beat it. Training finished on 2026-11-27 (chain index 3).

| File | sha256 |
|---|---|
| `model.onnx` | `08fd5c106023dfbe31ff399f0a4e40f7975c630c5ec6b0a9fbb09fa582b9dee3` |
| `fine_tuned.pth` (source weights) | `4c86cf78d06236bab9ed1b1dd90a102968cc80d95824075b4bd61c8137ce1382` |

Copy `model.onnx` and `model_provenance.json` together into the Unity project.

**Inputs:**
- `image` (batch, 3, 192, 192): RGB, normalized with mean 0.45 and standard deviation 0.22 (`dataset.py`);
- `view` (batch, 8): from `scripts/view_features.py`.

These are the same input shapes and preprocessing as `exports/ft_015_epoch1`.

**Outputs:** `heatmaps`, `angle_degrees`, `keypoints_norm`, `presence`, `angle_sigma_degrees`.

**Export fidelity:** the ONNX checker and an ONNX Runtime vs PyTorch comparison both passed (max abs diff: angle 6.9e-05°,
heatmaps 2.2e-06). See `model.check.json`. This checks the export, not accuracy or Unity runtime compatibility.

## What changed vs ft_015

ft_015 is the epoch-1 checkpoint; the full tables are in `runs/ft_016/comparison_ft015_ft016.md`.

- **Hypothesis:** training on the headset's own arc / tracked crops removes ft_015's tracked-crop bias (−5.8° at −20..0).
- **Frozen holdout** (v004_full test, n = 290):

  | | PCK@5 | angle MAE | bias |
  |---|---|---|---|
  | ft_015 | 0.790 | 5.68° | −0.15° |
  | ft_016 | 0.794 | 5.68° | −0.38° |

  The PCK@5 gate (≥ 0.90) fails for both.
- **Crop robustness** (val + test, n = 580):
  - tracked1.5 worst bin −5.9° → −4.5°, and MAE 6.01° → 5.63°: closer to the ≤ 4° target, but not there.
  - recorded MAE 5.72° → 5.42°, and it still passes.
  - full crop still fails (worst bin +8.8° → +8.3°), and its retained gain drops to 0.893 (< 0.90).

## Reproduce from the repository root

```bash
RKT_REPO_ROOT="$PWD" python runs/ft_016/code/scripts/export_onnx.py --run-dir runs/ft_016 --weights fine_tuned.pth --out exports/ft_016_epoch1/model.onnx
python runs/ft_016/code/scripts/check_onnx_export.py exports/ft_016_epoch1/model.onnx runs/ft_016/checkpoints/fine_tuned.pth --data-root datasets/synthetic/v007 --frames 16
```

The training, evaluation and post-check scripts used for this run are in `runs/ft_016/code/scripts/` (code snapshot),
`runs/ft_016/job/` (Slurm scripts, including the 2026-11-26 `/dev/shm` preflight and node exclusions) and
`analysis/ft016_prep/` / `analysis/ft016_post/` (post-training chain and comparison report).
