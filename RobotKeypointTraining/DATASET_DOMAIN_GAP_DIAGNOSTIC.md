# Real v002 vs. Synthetic v001 — Dataset Domain-Gap Diagnostic

**Date:** 2026-08-11  
**Scope:** Real dataset `datasets/real/v002`, synthetic dataset `datasets/synthetic/v001`, the Unity synthetic-data generator, runtime cropping, and the real fine-tuning path.  
**Primary conclusion:** The dominant issue is not insufficient randomization. It is **miscalibrated randomization combined with a synthetic/runtime crop mismatch**.

---

## Executive summary

Synthetic v001 is softer, cleaner, more centered, and geometrically broader than real v002. Its exposure range is also much wider than the relatively stable real capture session. These differences cause the model to spend capacity learning variation that is uncommon in deployment while underrepresenting the actual lab foreground, camera geometry, and crop scale.

The highest-value corrections are:

1. Keep real-data ingestion compatible with schema-v2 full-frame JPEGs and `crop_rect` labels.
2. Make the synthetic crop mathematically identical to the runtime crop.
3. Fit synthetic camera poses and field of view to the measured Quest distribution.
4. Reproduce the real hand, mounting rig, cables, and lab foreground.
5. Calibrate blur, exposure, color, and contrast to the real-session measurements.
6. Remove the 20% legacy synthetic mixture from the next controlled baseline.

## Sampled dataset comparison

| Property | Real v002 | Synthetic v001 |
|---|---:|---:|
| Samples | 3,200 | 124,976 |
| Stored format | 1280×960 JPEG full frames | 192×192 PNG crops |
| Typical content | Hand, mounting rig, cables, current lab | Floating arm over 58 older/generic backgrounds |
| Median arm length in crop | 0.479 | 0.376 |
| Tip–hinge orientation, p10–p90 | 11°–84° | −31°–142° |
| Median sampled sharpness | 0.0136 | 0.0033 |
| Luma mean, p10–p90 | 0.374–0.421 | 0.274–0.584 |
| Mean saturation | 0.417 | 0.321 |

By the sampled sharpness measure, synthetic images are approximately **3.5× softer** than real images. At the same time, synthetic exposure varies substantially more than the real session.

> These measurements are preserved from the supplied diagnostic message. The referenced `dataset_comparison_stats.json` was not present at its original task-specific path when this document was created, so rerun or recover the analysis before treating the values as a reproducible benchmark.

---

## Diagnosis and recommended fixes

### 1. Real-data ingestion

Schema-v2 real captures contain full-frame JPEGs, full-frame keypoint coordinates, and a per-frame `crop_rect`. A valid loader must:

- discover `.jpg`/`.jpeg` as well as legacy `.png` inputs;
- crop each full frame using `crop_rect`;
- convert keypoints from full-frame to crop-local coordinates;
- resize the crop to 192×192;
- retain visibility and provenance; and
- reject inconsistent image dimensions or invalid crop bounds.

**Current repository status:** This item appears resolved. [`scripts/fine_tune.py`](scripts/fine_tune.py) now discovers PNG/JPEG inputs at lines 112–135 and applies `crop_rect` with crop-local keypoint conversion at lines 166–224. `datasets/real/v002/session.json` is also valid JSON; the previously reported invalid `"z":F4` value is no longer present.

Keep this behavior covered by a loader test so schema-v2 support cannot silently regress.

#### Real v002 integrity check

The dataset structure is valid for training:

- all **3,200 images** have matching labels, with no missing or duplicate pairs;
- all files are readable schema-v2 records;
- every image's dimensions match its label metadata;
- every record contains a positive, in-bounds `crop_rect`; and
- all required provenance fields are present.

One minor annotation inconsistency remains:

| Check | Count |
|---|---:|
| Keypoints initially marked visible | 9,479 |
| Visible keypoints outside their declared crop | 64 |
| Affected proportion | 0.68% |
| In-crop visible keypoints retained as targets | 9,415 |

The loader safely converts the 64 out-of-crop points to invisible, so they do not generate target heatmaps and should not break training. The dataset is therefore **training-ready**, although these annotations should be corrected or explicitly documented in the next dataset revision. Do not mutate published v002 in place if its manifest is already being used for run provenance; publish the repair as a new version or an auditable metadata correction.

### 2. Match the synthetic crop to runtime

Runtime cropping floors each half-side at `modelInputSize × 0.55`; for a 192-pixel model input, the minimum full crop side is approximately:

```text
192 × 0.55 × 2 = 211.2 pixels
```

See `Assets/Scripts/Tracking/ForearmKeypointDetector.cs`, lines 1251–1258, in the Unity project.

The generator instead floors the crop side at `cropOutputSize.x × 2`, or 384 pixels for a 192-pixel output. See `Assets/Scripts/Training/SyntheticKeypointDataGenerator.cs`, lines 1943–1950. This makes the arm systematically smaller in synthetic crops and explains much of the observed arm-length difference.

The generator also samples width and height jitter independently at lines 1981–1992. That produces anisotropic stretching that runtime crops do not produce.

**Required change:**

- use the same half-side floor formula and constants as runtime;
- use a single isotropic scale jitter value for both dimensions;
- reduce translation jitter to a range supported by real crop statistics; and
- add a parity test that feeds the same projected keypoints to both crop implementations and compares the resulting rectangles.

### 3. Fit camera sampling to the real distribution

The reported real camera-to-base distance is **0.20–0.60 m**, with a median of **0.408 m**. The current generation scene samples **0.18–0.80 m**, uses a broad front/top sector, and applies off-axis placement with probability **0.75**. See `Assets/Scenes/MR Trainer 3DGS RobotDataset Generation 1.unity`, lines 425–438.

**Preferred approach:** Replay camera poses from real `camera_to_world_m` and `base_pose` observations, or fit an empirical distribution to those observations and add small perturbations. The synthetic camera should also use the measured Quest field of view, approximately **73°**, rather than the previous 60° assumption.

Avoid broad uniform sampling when the deployment geometry is narrow and repeatable. Preserve a small tail of out-of-distribution poses only as an explicit robustness set.

### 4. Reproduce real foreground structure

The largest semantic gap is the participant's hand plus the physical mounting apparatus and cables. The generation scene currently has an empty `realBackgroundFolder` at line 451.

**Required change:**

- capture empty Quest passthrough frames in the actual lab setup;
- populate and version the real-background set;
- add realistic participant hand/arm occlusion near and in front of the robot;
- include mounting hardware and cables in the rendered foreground; and
- measure occlusion frequency and severity in real captures, then match it synthetically.

Background-only compositing cannot reproduce a hand crossing in front of the robot. Foreground occlusion must be rendered or composited with depth-aware masks.

### 5. Reduce and calibrate photometric randomization

The generation scene currently specifies `blurSigma: 0.8`, while the synthetic training loader can apply another Gaussian blur. This double-softens synthetic images. The real session is warm and relatively stable, whereas synthetic v001 includes extreme dark/bright sessions and is comparatively gray.

**Required change:**

- disable or substantially reduce one blur stage;
- tune brightness, gamma, contrast, saturation, and noise against measured real distributions;
- sample correlated session-level lighting rather than independent extreme per-frame values; and
- retain a small, separately reported robustness tail instead of widening the main training distribution.

The target is not visual variety for its own sake. The target is a distribution that covers real operating conditions with a controlled safety margin.

### 6. Remove the legacy mixture for the next baseline

Legacy synthetic views are geometrically broader and frequently oversized or unusually oriented. Train the next baseline on the corrected, updated generator only. Add legacy data back only if it improves a genuinely session-held-out real test set.

---

## Controlled evaluation plan

Build four versioned synthetic datasets:

1. **Dataset A — Current updated-only baseline**  
   Exclude the legacy 20% mixture; otherwise preserve current updated-generator behavior.

2. **Dataset B — Geometry corrected**  
   Dataset A plus runtime-equivalent crops, Quest field of view, and empirical camera-pose sampling.

3. **Dataset C — Photometrically calibrated**  
   Dataset B plus calibrated color, exposure, contrast, noise, and sharpness.

4. **Dataset D — Foreground matched**  
   Dataset C plus real lab backgrounds and realistic hand/rig/cable foreground structure.

Train all four with identical model settings, seeds, split rules, sample counts, and compute budgets. Compare:

- PCK@5 and PCK@10 overall;
- per-keypoint PCK;
- error by arm scale, camera distance, orientation, and peripheral position;
- performance under hand/rig occlusion; and
- worst-case qualitative predictions.

Use a **completely separate real capture session** as the final test set. Do not randomly split adjacent frames from the same 10 Hz session across train, validation, and test: that leaks near-duplicate temporal neighbors and produces optimistic real-world scores. Prefer session-level splits; if only one session exists, split by contiguous time blocks as an interim measure and record the limitation.

## Acceptance criteria

Treat the domain-gap correction as successful only when:

- synthetic/runtime crop parity tests pass;
- the real v002 loader test passes on full-frame JPEG plus `crop_rect` labels;
- synthetic arm-scale and orientation quantiles approach the real-session quantiles;
- synthetic sharpness, luma, and saturation distributions approach the measured real ranges;
- Dataset B outperforms Dataset A on a session-held-out real test set;
- Datasets C and D provide incremental gains without degrading key subgroups; and
- the chosen dataset improves PCK@5/PCK@10 across multiple seeds, not only one run.

## Priority order

| Priority | Work item | Expected value |
|---:|---|---|
| P0 | Preserve and test schema-v2 real JPEG/`crop_rect` ingestion | Prevent invalid fine-tuning/evaluation |
| P0 | Make synthetic and runtime crops identical | Correct the largest known scale mismatch |
| P1 | Fit camera pose and Quest FOV to real measurements | Correct geometric domain mismatch |
| P1 | Remove double blur and calibrate photometrics | Correct sharpness/exposure mismatch |
| P1 | Add lab backgrounds and foreground hand/rig occlusion | Correct the strongest semantic mismatch |
| P2 | Re-evaluate the legacy mixture | Remove unsupported geometric variation |
| P2 | Run four-dataset controlled ablation | Attribute gains and select the release dataset |

## Relevant files

### Training repository

- [`scripts/fine_tune.py`](scripts/fine_tune.py) — real dataset discovery, crop handling, split logic, and fine-tuning.
- [`scripts/dataset.py`](scripts/dataset.py) — synthetic augmentation, including probabilistic Gaussian blur.
- [`datasets/real/v002/manifest.json`](datasets/real/v002/manifest.json) — schema-v2 dataset metadata.
- [`datasets/real/v002/session.json`](datasets/real/v002/session.json) — capture, crop, intrinsics, and calibration metadata.

### Unity project

- `Assets/Scripts/Tracking/ForearmKeypointDetector.cs` — runtime crop definition.
- `Assets/Scripts/Training/SyntheticKeypointDataGenerator.cs` — synthetic crop, jitter, camera, and rendering behavior.
- `Assets/Scenes/MR Trainer 3DGS RobotDataset Generation 1.unity` — serialized generator configuration.
