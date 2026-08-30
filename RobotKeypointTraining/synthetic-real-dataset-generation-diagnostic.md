# Synthetic-to-Real Forearm Dataset and Generation Pipeline Diagnostic

> Last analyzed: 2026-08-14  
> Unity commit: `4bad7574105636a69386187af6e95512fc7cc911`  
> Unity version: `6000.3.16f1`  
> Scope: focused, read-only audit of synthetic generation, real capture, crop/preprocess parity, label geometry, dataset ingestion, and evaluation design  
> Unity project: `C:/Users/anonuser/Documents/GitHub/MR-Neuro-Exam-Task-Trainer---Unity6`  
> Training repository inspected: `C:/Users/anonuser/Documents/GitHub/RobotKeypointTraining`

## Executive summary

The current synthetic dataset is not failing because it lacks enough randomization. It is failing because several synthetic invariants do not match the real/runtime pipeline:

1. **The keypoint geometry is not version-consistent.** The synthetic generation scene, the checked-in runtime scene, and every label in real `v002` contain different geometry definitions. This can create systematically different labels even when rendering and camera sampling are perfect.
2. **The generator's crop is not the runtime crop.** The generator forces a minimum 384 px crop while the runtime minimum is approximately 211 px, then applies independent width and height jitter. The measured result is a smaller and more variable synthetic arm.
3. **The camera model and pose distribution are mismatched.** Synthetic uses a 60 degree square camera, distances up to 0.8 m, a broad front/top sector, and aggressive off-axis sampling. Quest data reports approximately 72.96 degrees horizontal FOV, and real camera-to-base distances were 0.20-0.60 m.
4. **The synthetic scene omits the dominant real context.** Real crops contain the current test fixture, floor, cables, mounting hardware, and frequent human hand/arm occlusion. The active generator has no real-background folder and renders a floating robot over 58 generic backgrounds.
5. **Photometric randomization is broader and softer than the target.** Updated synthetic images were about 3.5 times softer by the audit's relative sharpness measure, with much wider exposure variation. Training adds another blur stage.
6. **Real `v002` is not train-ready for the current fine-tune loader.** It contains 1280x960 JPEG full frames and full-frame keypoints; the loader accepts only PNG images and assumes crop-local labels. `v002` also lacks a dataset manifest, and its `session.json` is invalid JSON.
7. **Generation is not transaction-safe or reproducible.** The generator has no generation seed, does not emit its effective configuration, does not refuse a non-empty output directory, and does not bind output to a geometry/profile hash or Unity commit.

The recommended strategy is to build a new synthetic `v002` from **shared geometry and crop code**, render through the **recorded Quest camera model**, sample primarily from an **empirical real pose prior**, calibrate appearance to measured real statistics, and validate every generator change on a **separate real capture session**. More unconstrained randomization should not be the first response.

## Priority findings

| ID | Severity | Confidence | Finding |
|---|---|---|---|
| DG-001 | High | Confirmed | Synthetic scene, runtime scene, and real labels disagree on keypoint/hinge geometry |
| DG-002 | High | Confirmed | Synthetic crop floor and jitter do not match runtime preprocessing |
| DG-003 | High | Confirmed | Real `v002` is incompatible with the current fine-tune loader and lacks valid metadata |
| DG-004 | High | Confirmed | Synthetic camera projection and pose density differ substantially from Quest data |
| DG-005 | High | Confirmed | Hands, fixture geometry, and target-environment context are missing from synthesis |
| DG-008 | High | Confirmed | Generation output is neither reproducible nor transaction-safe |
| DG-006 | Medium | Confirmed | Photometric randomization is too broad and blur is stacked across two stages |
| DG-007 | Medium | Confirmed | GPU and CPU background compositing implement different crop semantics |
| DG-009 | Medium | Confirmed | The 20% legacy mixture broadens outdated geometry/view distributions |
| DG-010 | Medium | Confirmed/Likely | Frame-random real splits leak single-session temporal context |
| DG-011 | Medium | Likely | Real and synthetic optical-occlusion supervision semantics differ |
| DG-012 | Medium | Confirmed | Real-background textures leak across repeated generation runs |

## Audit coverage

### Checked

- `SyntheticKeypointDataGenerator` in full, including setup, sampling, projection, crop, GPU/CPU compositing, photometrics, visibility, writing, and cleanup.
- `SyntheticKeypointDataGeneratorWindow`, the serialized dataset-generation scene, `GenerateBackgrounds`, and both generation/preprocess shaders.
- Runtime `ForearmKeypointDetector` crop, preprocessing, geometry loading, real-frame capture, label generation, QA, and session manifest behavior.
- `FullFrameCaptureWriter`, `FrameLabel`, and `KeypointGeometry`.
- Synthetic `v001` and real `v002` inventory, metadata, representative images, 500-image sampled photometric statistics per source, keypoint distributions, crop sizes, camera distances, and label geometry.
- Python synthetic and real training loaders, augmentation, and train/validation/test split logic.

### Not checked or not executed

- Unity Play Mode generation was not run.
- No Quest build, headset capture, Sentis inference, or Android build was executed.
- No GPU/CPU composite pixel-difference test currently exists, so shader-path parity was assessed statically.
- No model was retrained during this audit.
- Visual occlusion frequency was not exhaustively annotated; hand/fixture occlusion findings are based on representative contact sheets and the label-generation semantics.

## Evidence and methodology

### Datasets

| Dataset | Images | Labels | Other evidence | Effective composition |
|---|---:|---:|---|---|
| Real `v002` | 3,200 JPEG | 3,200 JSON | 320 QA JPEGs, intrinsics, session metadata | One Quest 3 session, full-frame schema v2 |
| Synthetic `v001` | 124,976 PNG | 124,976 JSON | 58 backgrounds, manifest, mix metadata | 99,981 updated + 24,995 fully-visible legacy |

Real image statistics were measured after applying each label's `crop_rect` and resizing the square crop to 192x192, which is the intended detector input. Synthetic images were already 192x192. Photometric statistics used 500 deterministic samples from each source. Sharpness is variance of a discrete Laplacian after resizing to 96x96; it is a relative comparison, not a camera calibration unit.

The full sampled statistics are stored outside the repository at:

`C:/Users/anonuser/.codex/visualizations/2026/08/12/019ff3c2-d993-7060-aca9-f859fd892189/dataset_comparison_stats.json`

Contact sheets used for visual review are in the same directory:

- `real_crop_contact_sheet.jpg`
- `updated_contact_sheet.jpg`
- `legacy_contact_sheet.jpg`

## Pipeline map

```mermaid
flowchart LR
    subgraph Synthetic["Synthetic generation"]
        SGeom["SparsePoseSolver geometry"] --> SPose["Hinge + camera sampler"]
        SPose --> SRender["1024x1024 3DGS render\n60 degree camera"]
        SRender --> SAlpha["Splat-alpha validation"]
        SAlpha --> SCrop["Synthetic arc crop\n+ 15% jitter"]
        SBg["Generic/real background loader"] --> SComp["GPU or CPU composite"]
        SCrop --> SComp
        SComp --> SPhoto["Gamma/brightness/contrast\nblur/noise/color shift"]
        SPhoto --> SOut["192x192 PNG + JSON"]
    end

    subgraph Runtime["Quest runtime and real capture"]
        RCam["Quest passthrough\n1280x960 + intrinsics"] --> RCrop["Runtime arc crop"]
        RGeom["SparsePoseSolver geometry\n+ anchor/BLE state"] --> RCrop
        RCrop --> RPre["GPU crop + resize\nlinear-to-sRGB + normalize"]
        RPre --> Model["Sentis keypoint model"]
        RCam --> RWriter["Full-frame JPEG writer"]
        RGeom --> RLabel["FK full-frame labels"]
        RCrop --> RLabel
        RLabel --> RWriter
    end

    SOut --> Train["Synthetic loader + augment"]
    RWriter --> Prep["Required offline crop/label preparation"]
    Prep --> FineTune["Real fine-tune loader"]
    Train --> ModelTrain["Model training"]
    FineTune --> ModelTrain
```

The dominant problem is that the boxes with similar names are not yet equivalent: synthetic geometry, camera projection, crop floor, jitter, compositing, and appearance do not reproduce the runtime boxes.

## Dataset comparison findings

### Photometric comparison

| Metric | Real crop | Updated synthetic | Interpretation |
|---|---:|---:|---|
| Mean RGB | `(0.469, 0.387, 0.279)` | `(0.471, 0.417, 0.353)` | Synthetic is less warm; blue is too high relative to real |
| Luma mean, p10/median/p90 | `0.374 / 0.398 / 0.421` | `0.274 / 0.404 / 0.584` | Similar median, but synthetic exposure is much broader |
| Luma std, mean | `0.137` | `0.126` | Synthetic has slightly less within-image contrast on average |
| Saturation, median | `0.414` | `0.308` | Synthetic is substantially grayer |
| Dark-pixel fraction, mean | `0.0049` | `0.0260` | Synthetic produces many more very dark images/pixels |
| Sharpness, median | `0.0136` | `0.00331` | Synthetic is approximately 3.5-4 times softer by this measure |

The active generation scene applies blur sigma `0.8` to every output and samples gamma `0.8-1.3`, brightness `0.7-1.3`, and contrast `0.7-1.3` (`Assets/Scenes/MR Trainer 3DGS RobotDataset Generation 1.unity:453-458`). The synthetic training loader then applies Gaussian blur with 70% probability (`RobotKeypointTraining/scripts/dataset.py:145-147`). This is double domain randomization rather than a measured Quest image model.

### Geometry and framing comparison

| Metric | Real crop | Updated synthetic | Legacy synthetic |
|---|---:|---:|---:|
| Tip-to-hinge length, p10/median/p90 (crop fraction) | `0.341 / 0.479 / 0.595` | `0.199 / 0.376 / 0.568` | `0.236 / 0.435 / 0.733` |
| Tip-to-hinge image angle, p10/median/p90 | `11.0 / 40.5 / 84.1 deg` | `-31.4 / 83.8 / 142.1 deg` | `-97.6 / 53.6 / 136.8 deg` |
| Mean hinge position `(x,y)` | `(0.285, 0.298)` | `(0.500, 0.357)` | `(0.479, 0.428)` |
| Mean tip position `(x,y)` | `(0.583, 0.565)` | `(0.492, 0.621)` | `(0.498, 0.556)` |

Real crops are strongly biased toward a diagonal physical setup. Updated synthetic samples are approximately centered in X and much broader in orientation. The legacy subset is broader still. The synthetic distribution contains useful robustness cases, but the target-domain density is too low.

Real crop side distribution was 652-960 px, with median 960 px and only 15/3,200 fallback crops. Real camera-to-base distance was 0.199-0.597 m, with median 0.408 m. The generator samples 0.18-0.80 m and forces 45% of frames into 0.18-0.35 m (`SyntheticKeypointDataGenerator.cs:808-811`).

### Visibility and scene content

- Real visible fractions were 100% tip, 100% midpoint, and 95.6% hinge according to labels.
- Updated synthetic visible fractions were 98.8% tip, 99.8% midpoint, and 98.8% hinge.
- Real visibility is based on projection into the image, not optical occlusion (`ForearmKeypointDetector.cs:1612-1622`). Hands or fixture components can cover a keypoint while its label remains visible.
- Synthetic visibility checks splat self-occlusion and a 5x5 alpha probe, but the active scene has flat occluders disabled and no realistic foreground hand layer.
- Real crops repeatedly contain the participant's hand/arm, the current mount, rails, electronics, cables, tools, and floor. Synthetic crops usually show an isolated/floating arm over a different room or a solid color.

This is not only a background-style gap. It is a foreground topology and contextual-geometry gap.

## Detailed findings

### DG-001 - Geometry definitions and midpoint kinematics are not version-consistent

**Domain:** Label correctness and provenance  
**Severity:** High  
**Confidence:** Confirmed  
**Remediation size:** Medium

#### Observation

Three authoritative-looking sources disagree:

| Source | Elbow keypoint | Forearm tip | Hinge rotation pivot | Base scale |
|---|---|---|---|---|
| Synthetic generation scene | `(0,0,0)` | `(0,1.25,-0.11)` | `(-0.012,0.023,0)` | transform scale `0.2` |
| Checked-in runtime scene | `(0,0,0.17)` | `(0,1.3,-0.12)` | `(-0.012,0.023,0)` | transform scale `0.2` |
| All 3,200 real `v002` labels | `(0,0,0.17)` | `(0,1.3,-0.12)` | `(0,0,0.17)` | `(0.2,0.2,0.2)` |

Evidence:

- `Assets/Scenes/MR Trainer 3DGS RobotDataset Generation 1.unity:691-706`
- `Assets/Scenes/MR Trainer 3DGS.unity:6340-6355`
- `datasets/real/v002/labels/*.json` in the training repository; the geometry tuple is identical across all 3,200 files.

There is also a midpoint-definition risk. Synthetic projection computes the midpoint in world/base-local space between the static elbow keypoint and the rotated tip (`SyntheticKeypointDataGenerator.cs:1592-1607`). The checked detector precomputes an unrotated local midpoint and sends it through forearm-group hinge rotation (`ForearmKeypointDetector.cs:410-425`, `1557-1560`). Those formulas are not generally equivalent when the static elbow keypoint and hinge rotation pivot differ.

The real `v002` labels include a `derivation` field not present in the checked-in `KpLocalLabel` class, and `session.json` contains output that the checked-in `FormatVec` implementation should not produce. This strongly indicates that the capture binary is not reproducibly tied to the checked commit.

#### Impact

The model can be trained to place heatmaps at a systematically different physical point or along a different hinge arc than the runtime expects. Appearance-domain improvements cannot correct inconsistent supervision geometry.

#### Recommendation

Create a versioned `ForearmGeometryProfile` ScriptableObject that contains:

- elbow keypoint, tip keypoint, and explicit midpoint rule;
- hinge rotation pivot and axis;
- base scale;
- hinge range;
- geometry schema version and content hash.

`SparsePoseSolver`, `ForearmKeypointDetector`, alignment verification, and `SyntheticKeypointDataGenerator` should consume the same asset. Remove duplicated serialized geometry from scenes or assert equality at startup. Record the profile GUID, schema version, and hash in every real session and synthetic manifest.

Implement one shared function for all three FK keypoints. Do not independently derive midpoint geometry in the generator and runtime detector.

#### Validation

- EditMode test: identical profile + pose + angle produces identical world keypoints in generator and detector code paths to within `1e-6` m.
- Reproject 100 recorded `v002` poses with the recorded geometry profile and require sub-pixel agreement with stored labels, or explicitly version and migrate labels if the old geometry was wrong.

### DG-002 - Synthetic arc crop does not match the runtime crop

**Domain:** Preprocessing correctness  
**Severity:** High  
**Confidence:** Confirmed  
**Remediation size:** Small to medium

#### Observation

The runtime computes a square crop with:

- minimum visible extent 48 px;
- half-side floor `modelInputSize * 0.55`;
- square crop shifted into frame;
- runtime crop jitter zero in the checked scene.

Evidence: `ForearmKeypointDetector.cs:1029-1112`, `Assets/Scenes/MR Trainer 3DGS.unity:6470-6473`.

The generator instead uses:

- minimum visible extent 32 px;
- minimum side `cropOutputSize.x * 2`, or 384 px;
- independent X/Y translation and independent width/height scaling;
- 15% serialized jitter.

Evidence: `SyntheticKeypointDataGenerator.cs:1936-1954`, `1981-1992`, and generation scene lines `469-473`.

For a 192 input, the runtime minimum side is approximately `192 * 0.55 * 2 = 211` px. The generator minimum is 384 px. Independent `jw` and `jh` then make the crop rectangular before it is resized to a square, introducing anisotropic deformation absent at runtime.

#### Impact

Synthetic arms are systematically smaller and sometimes stretched. This is directly consistent with the measured median tip-to-hinge length of 0.376 synthetic versus 0.479 real.

#### Recommendation

Extract crop computation into a shared, pure `ArcCropUtility` used by both pipelines. It should accept projected arc points, image dimensions, model input size, padding, and minimum visible extent. Run synthetic generation with crop jitter zero until parity is established. If jitter is later reintroduced, use one isotropic scale factor and bounded translation while preserving a square crop.

Prefer rendering the synthetic full source frame at 1280x960 with Quest intrinsics, then applying the exact runtime crop, rather than approximating runtime behavior inside a 1024x1024 render.

#### Validation

- Golden tests from recorded full-frame labels: generator/runtime utility must reproduce each stored `crop_rect` exactly from the same geometry and camera state.
- Assert `width == height` after every synthetic crop operation.
- Distribution gate: synthetic median arm length within 10% of a calibration real set.

### DG-003 - Real `v002` cannot be consumed correctly by the current fine-tune loader

**Domain:** Dataset ingestion  
**Severity:** High  
**Confidence:** Confirmed  
**Remediation size:** Small to medium

#### Observation

Real `v002` contains 1280x960 `real_*.jpg` images and full-frame keypoints. `RealCropDataset` searches for `real_*.png`, opens `<stem>.png`, resizes the whole image, and never applies `crop_rect` (`RobotKeypointTraining/scripts/fine_tune.py:116-124`, `159-160`).

`v002` also has no `manifest.json`. Its `session.json` is invalid JSON because `forearm_rotation_offset.z` is emitted as `F4` rather than a number.

#### Impact

The dataset either raises “no labeled real crops,” or a manual JPEG-to-PNG conversion would silently train on a squashed full frame with untransformed full-frame coordinates. Both outcomes prevent trustworthy fine-tuning.

#### Recommendation

Add a versioned preparation tool, for example `scripts/prepare_real_full_frames.py`, which:

1. validates `session.json` and every label;
2. opens JPEG or PNG source frames;
3. applies `crop_rect` using top-down coordinates;
4. resizes to 192x192 using the same interpolation convention as runtime;
5. transforms keypoints to crop-local coordinates without clamping visible points back into frame;
6. preserves source label, session ID, timestamp, trust flags, crop fallback, and geometry hash;
7. writes an immutable train-ready dataset version and manifest;
8. produces QA overlays and rejects image/label mismatches.

The fine-tune loader should consume only a manifest-declared train-ready layout, or explicitly support full-frame schema v2. Silent format inference should be avoided.

#### Validation

Compare 100 prepared offline crops with `captureAlsoSaveCrop` device outputs. Require label error below 0.25 px and a small documented image MAE.

### DG-004 - Camera projection and pose sampling do not represent the real operating density

**Domain:** Geometric domain matching  
**Severity:** High  
**Confidence:** Confirmed  
**Remediation size:** Medium

#### Observation

- Synthetic generation camera FOV is 60 degrees (`generation scene:353`).
- Quest intrinsics report approximately 72.9557 degrees horizontal FOV.
- Synthetic source render is square 1024x1024; real source frames are 1280x960 with recorded `fx`, `fy`, `cx`, and `cy`.
- Generator distance range is 0.18-0.80 m with a close-range mixture; real distance is 0.199-0.597 m.
- Generator samples azimuth offsets `-90..90`, elevation offsets `0..90`, 5% full-sphere tail, and 75% deliberate off-axis placement.
- Real image-chain angles and keypoint centers are much more concentrated and diagonally biased.

#### Impact

The model spends capacity on poses, scales, rotations, and truncation patterns that are uncommon in the real setup while seeing too few high-density target poses. Camera FOV mismatch also changes perspective and the relationship between distance, arc envelope, and crop size.

#### Recommendation

Implement an empirical camera sampler:

- express each recorded camera pose relative to the recorded base pose;
- reserve a calibration subset of real sessions, separate from evaluation;
- sample a recorded relative pose and add small translation/rotation jitter;
- reproduce the recorded camera projection matrix from `fx`, `fy`, `cx`, `cy`, width, and height;
- use an explicit exploration tail (for example 10-20%) rather than making the whole distribution broad.

An initial range-only fallback could use 0.20-0.60 m and approximately 73 degree FOV, but replaying the joint pose distribution is preferred because orientation, distance, and crop position are correlated.

#### Validation

Compare real and synthetic distributions for camera-relative pose, keypoint center, tip-to-hinge length, chain angle, truncation, and crop side. Use task-space distances, not only RGB similarity.

### DG-005 - Real foreground and fixture context are absent

**Domain:** Visual domain matching  
**Severity:** High  
**Confidence:** Confirmed  
**Remediation size:** Medium to large

#### Observation

The active scene has `realBackgroundFolder` empty and flat occluders disabled (`generation scene:451`, `465`). It uses 58 generic backgrounds. Real crops contain the current mounting fixture and frequent hands/arms in front of or touching the robot.

The existing background compositor is a two-layer `robot over background` model. It cannot place a hand or fixture component in front of the robot, cast contact shadows, or reproduce context tied to camera pose.

#### Impact

The detector can learn a clean synthetic silhouette and background boundary unavailable in real passthrough. Keypoints near hands, black fixture components, or the cropped base encounter entirely different edges and occlusion patterns.

#### Recommendation

Use three explicit visual layers:

1. **Environment:** Quest-captured empty-room/fixture backgrounds at the target intrinsics, ideally captured with the robot removed or inpainted.
2. **Robot:** the Gaussian-splat render with verified alpha and geometry.
3. **Foreground:** realistic hand/arm/tool occluders with alpha or depth, sampled near physically plausible contact regions.

If the mounting rig is fixed relative to the robot, represent it as scene geometry or a camera-consistent foreground layer rather than an unrelated background. Measure actual hand/occlusion frequency before choosing probabilities. Do not re-enable the legacy flat rectangles/ellipses as a substitute.

#### Validation

- Stratify real evaluation by hand present/absent, fixture overlap, and keypoint occlusion.
- Require improvements in both strata; an overall score can hide failure under occlusion.

### DG-006 - Photometric randomization is over-broad and over-softened

**Domain:** Appearance domain matching  
**Severity:** Medium  
**Confidence:** Confirmed  
**Remediation size:** Small

#### Observation

The real session is warm and photometrically narrow. Synthetic median brightness is similar, but its p10-p90 exposure range is far wider, saturation is lower, and sharpness is much lower. Generator blur and loader blur stack.

#### Impact

Excessive invariance pressure can remove fine edges and material cues needed to localize tip, midpoint, and hinge. Exposure extremes consume dataset volume without increasing target-domain density.

#### Recommendation

- Calibrate photometric parameters from several real sessions, not one.
- Reduce or disable generator blur first, then decide whether residual training blur is needed.
- Tighten session gamma/brightness/contrast around measured distributions.
- Match per-channel color statistics or use a small learned color-transfer stage for background/robot composites.
- Preserve a modest exploration tail instead of uniform extreme ranges.

As an initial ablation only, test gamma `0.95-1.05`, brightness `0.9-1.1`, contrast `0.9-1.1`, and blur `0-0.3`, with training blur disabled. Final values should be selected by held-out real metrics and measured image statistics.

#### Validation

Gate generated data on per-channel mean/std, luma quantiles, saturation, dark/clipped fractions, and sharpness. The gate should compare distributions, not force every frame to the same appearance.

### DG-007 - GPU and CPU background compositing are not equivalent

**Domain:** Rendering correctness  
**Severity:** Medium  
**Confidence:** Confirmed  
**Remediation size:** Small

#### Observation

The CPU path composites robot and background at full render resolution and then crops the composite (`SyntheticKeypointDataGenerator.cs:894-903`). The GPU shader crops the robot using `srcUV`, but samples the background using output `i.uv` (`Assets/Shaders/DataGenComposite.shader`). Therefore, every GPU output remaps the entire background into the 192 crop instead of applying the same crop transform used for the robot.

The shader comment claims quality equivalence to the CPU path, but the sampling semantics differ.

#### Impact

Background scale and local context are inconsistent with the synthetic camera and robot crop. CPU/GPU A/B results are not a valid implementation-parity comparison.

#### Recommendation

Define the intended behavior explicitly:

- If a background represents a full camera frame, sample it with the same `srcUV` crop as the robot.
- If a background is an abstract crop texture, rename the mode and record it in the manifest.

Add a GPU/CPU golden-frame test with photometrics disabled and require near-identical pixels.

### DG-008 - Generator output is not reproducible or transaction-safe

**Domain:** Dataset integrity and reproducibility  
**Severity:** High  
**Confidence:** Confirmed  
**Remediation size:** Medium

#### Observation

- Generation does not initialize a seed. The only `Random.InitState` call is for Scene-view preview and restores the old state.
- `_photoRand` is constructed without a seed.
- Output directories are created if missing, but a non-empty output is accepted and overwritten by index. Skipped frames from a new run can leave stale images or labels from an earlier run.
- Image writes are asynchronous while labels are synchronous; worker exceptions are not surfaced into a failed dataset state.
- No generator manifest records effective scene values, code commit, color space, camera projection, geometry, splat assets, background hashes, seed, output counts, drop counts, or GPU/CPU path.
- `outputResolution` is exposed in the inspector and log but is unused; actual output is `cropOutputSize`.

#### Impact

A dataset can contain mixed runs, unpaired samples, or irreproducible generation choices while still looking structurally valid. Later audit cannot prove which scene/profile produced synthetic `v001`.

#### Recommendation

- Require a seed and derive independent RNG streams for pose, background, photometric, and occlusion sampling.
- Generate into a new empty `<dataset>.partial` directory. Refuse existing content unless the operator explicitly selects a resume mode with a validated journal.
- Write a `generation_manifest.json` at start, then finalize it only after the writer drains, every pair validates, and counts/hashes are computed.
- Mark output `failed` if any writer task fails.
- Rename or remove `outputResolution` to eliminate misleading configuration.
- Snapshot all profile values and asset identifiers, rather than relying only on a mutable scene.

#### Validation

Two 100-frame runs with the same seed and assets must produce identical inventory and content hashes. A different seed should change content while preserving configured distribution gates.

### DG-009 - The 20% legacy mixture broadens the wrong parts of the distribution

**Domain:** Dataset composition  
**Severity:** Medium  
**Confidence:** Confirmed  
**Remediation size:** Small

#### Observation

Synthetic `v001` mixes all 99,981 updated samples with 24,995 legacy samples selected specifically because all three keypoints are visible. Legacy geometry/orientation is broader and includes more extreme arm scales. The selection also changes visibility statistics by construction.

#### Impact

One fifth of training reinforces an older generator distribution after an updated-view generator was introduced to address viewpoint mismatch. Synthetic validation shares the same mix, so it cannot reveal whether legacy data harms real transfer.

#### Recommendation

Use updated-only data for the first corrected baseline. Reintroduce legacy data only as an explicit ablation, sampled as a small exploration tail and accepted only if it improves a separate real-session holdout.

### DG-010 - Frame-random real splits leak temporal/session context

**Domain:** Evaluation validity  
**Severity:** Medium  
**Confidence:** Confirmed for split mechanism; likely for score inflation  
**Remediation size:** Small to medium

#### Observation

Real `v002` is a single 10 Hz session. `RealCropDataset` uses a random permutation of individual frame IDs for the frozen test and another shuffle for train/validation (`fine_tune.py:133-142`). Adjacent frames from the same room, wearer, calibration, and motion sequence can appear in all splits.

#### Impact

Reported real validation/test performance can overestimate deployment generalization. Model selection may reward memorization of one session's fixture, color, and trajectory.

#### Recommendation

- Split by capture session first.
- Within a session, keep contiguous time blocks together if block-level analysis is needed.
- Collect at least three independent sessions varying wearer, start pose, lighting, camera trajectory, and calibration; reserve at least one entire session for final evaluation.

### DG-011 - Optical occlusion semantics differ between real and synthetic labels

**Domain:** Supervision semantics  
**Severity:** Medium  
**Confidence:** Likely  
**Remediation size:** Medium

#### Observation

Real full-frame labels mark a keypoint visible when its 3D projection is inside the image. They do not test whether a hand or fixture covers the pixel. Synthetic labels test splat alpha and a coarse base AABB self-occlusion path, but have no active realistic foreground occlusion.

#### Impact

Some real heatmaps may supervise an optically hidden point as a full-confidence target, while synthetic images rarely teach the model how to infer under realistic occlusion. Evaluation also counts these targets as ordinary visible points.

#### Recommendation

Define the task explicitly:

- If hidden keypoints should be inferred, retain a target but add an `occluded` flag and report visible/occluded metrics separately.
- If hidden points should not be supervised, use an occlusion-aware loss mask.

Annotate a representative real subset for optical visibility and use the same semantic definition in synthetic foreground compositing.

### DG-012 - Enabling real backgrounds will expose a native texture leak

**Domain:** Editor generation reliability  
**Severity:** Medium  
**Confidence:** Confirmed  
**Remediation size:** Small

#### Observation

`LoadRealBackgrounds` can allocate up to 200 pre-resized 1024x1024 RGBA textures. `CleanupCamera` destroys `_backgroundTextures` but never destroys or clears `_realBgTextures`. Repeated runs can retain approximately 800 MiB of native texture data per full real-background load, excluding overhead.

#### Impact

The recommended real-background improvement can cause Editor memory growth, slowdowns, or failure during repeated dataset iterations.

#### Recommendation

Destroy and clear `_realBgTextures` during cleanup, and add memory logging or a small repeated-run test.

## Healthy implementation areas

- Real schema v2 records full-frame images, crop rectangles, intrinsics, camera-to-world matrices, base pose, BLE age/calibration, geometry, alignment state, and trust flags. This is the right foundation for offline correction.
- Full-frame capture uses a bounded queue and byte budget rather than unbounded memory growth.
- QA overlays are generated separately from training images and include crop, keypoints, angle, trust, and failure reasons.
- Synthetic labels are exported in canonical tip/mid/hinge order and top-down coordinates.
- Splat-alpha validation avoids keeping geometrically projected targets that do not overlap rendered splat pixels.
- The generator pauses live inference during generation and has a GPU path designed to reduce readback bandwidth.
- Runtime preprocessing explicitly converts linear passthrough samples to sRGB before applying the same normalization used by training.
- Synthetic mix provenance is recorded after assembly, even though original generator provenance is incomplete.

## Recommended implementation blueprint

### Phase 0 - Freeze geometry and provenance

1. Add `ForearmGeometryProfile` and migrate all generator/runtime geometry consumers to it.
2. Decide which `v002` geometry is physically correct by replaying its labels against QA and the alignment verifier.
3. Assign a new geometry schema version; do not silently reinterpret old labels.
4. Add `SyntheticGenerationProfile` containing camera, crop, background, photometric, and occlusion settings plus a seed.
5. Add transaction-safe output and a finalized generation manifest.

**Exit gate:** a real session and synthetic dataset can both name the exact same geometry hash and code commit.

### Phase 1 - Establish exact camera/crop/preprocess parity

1. Render a 1280x960 synthetic source frame using a projection matrix built from Quest intrinsics.
2. Replace generator crop code with shared runtime crop code.
3. Disable crop jitter and photometric randomization.
4. Fix background crop sampling so GPU and CPU paths match.
5. Generate a 100-frame golden batch with QA.

**Exit gates:** identical crop rectangles from identical inputs; square crops only; CPU/GPU label delta below 0.25 px; documented low pixel MAE.

### Phase 2 - Match task-space geometry distributions

1. Build an empirical relative-camera-pose sampler from calibration real sessions.
2. Use 80-90% target-density sampling and 10-20% controlled exploration.
3. Generate updated-only synthetic `v002`; keep legacy out of the baseline.
4. Gate keypoint-center, chain-angle, arm-length, crop-size, camera-distance, hinge-angle, and truncation distributions.

**Exit gate:** major real task-space quantiles are within agreed tolerances, initially 10% for scale/center statistics.

### Phase 3 - Match real appearance and occlusion

1. Capture environment/fixture backgrounds with Quest intrinsics and no duplicate robot.
2. Add camera-consistent fixture geometry or foreground layers.
3. Add realistic hand/arm occluders with explicit visibility semantics.
4. Calibrate color/exposure/sharpness from multiple sessions.
5. Remove stacked blur and restore only the amount supported by held-out performance.

**Exit gate:** photometric distribution checks pass and occlusion-stratified real metrics improve.

### Phase 4 - Make real data train-ready and evaluation trustworthy

1. Implement full-frame-to-crop preparation with provenance retention.
2. Repair or regenerate `v002` session metadata and create a manifest.
3. Collect multiple sessions and split by session, not frame.
4. Add visible/occluded and center/periphery evaluation strata.

**Exit gate:** the training loader rejects malformed or incompatible datasets before training, and final evaluation uses a never-tuned-on session.

## Proposed ablation matrix

| Run | Geometry/crop | Camera sampler | Appearance | Context/occlusion | Purpose |
|---|---|---|---|---|---|
| A | Current updated-only | Current | Current | Current | Reproducible reference |
| B | Shared geometry + exact runtime crop | Current | None/minimal | Current | Isolate label/framing correction |
| C | B | Quest intrinsics + empirical poses | None/minimal | Current | Isolate geometric domain density |
| D | C | Empirical | Calibrated | Current | Isolate photometric correction |
| E | C | Empirical | Calibrated | Real backgrounds + hands/fixture | Full proposed generator |
| F | E | Empirical + exploration tail | Calibrated | Full | Test robustness tail |
| G | E + legacy 5-10% | Empirical | Calibrated | Full | Test whether legacy adds value |

Every run should use identical training hyperparameters and multiple seeds. Select changes on real validation sessions and report the untouched final session only at the end.

## Validation metrics and release gates

### Dataset integrity

- JSON parse success: 100%.
- Image/label pairing: 100%.
- Canonical keypoint order and count: 100%.
- No stale/unowned files in a finalized dataset.
- Repeated same-seed generation produces identical content hash.
- Manifest records generator profile, geometry hash, Unity commit, splat/background assets, seed, and final counts.

### Geometry/preprocess parity

- Generator/runtime world keypoints: less than `1e-6` m difference from the shared function.
- Offline/device crop label difference: less than 0.25 px at 192x192.
- GPU/CPU composite pixel difference: establish and enforce a golden tolerance with photometrics off.
- All non-fallback crops square and within source bounds.

### Distribution checks

- Camera-to-base distance and orientation quantiles.
- Crop side and fallback rate.
- Keypoint center, tip-to-hinge length, and chain angle.
- Hinge-angle distribution.
- Per-channel mean/std, luma quantiles, saturation, clipping, darkness, and sharpness.
- Occlusion and truncation frequencies by keypoint.

### Model metrics

- PCK@5 and PCK@10 per keypoint.
- Median and p90 pixel error.
- Metrics by center/mid/periphery crop band.
- Metrics by hand present/absent and visible/occluded.
- Metrics by hinge-angle bin and camera-distance bin.
- Synthetic retention metric to detect catastrophic forgetting after real fine-tuning.

## Immediate recommended order

1. **Resolve DG-001:** choose and share one geometry profile; determine whether real `v002` labels require migration.
2. **Resolve DG-003:** build the full-frame real preparation/validation tool so real evaluation is valid.
3. **Resolve DG-002 and DG-007:** exact crop and GPU/CPU composite parity.
4. **Resolve DG-004:** Quest projection and empirical pose sampling.
5. Generate an updated-only deterministic synthetic baseline.
6. Calibrate photometrics and add realistic context/occlusion.
7. Collect independent real sessions and run the ablation matrix.

## Audit limitations and confidence notes

- Findings marked Confirmed come from direct code, serialized scene, metadata, or dataset measurements.
- The physical correctness of any one geometry profile is not established by static inspection. The discrepancy is confirmed; choosing the correct profile requires QA/reprojection against the physical robot.
- The exact Unity revision used to capture real `v002` is unknown. Its serialized label fields do not match the checked-in schema, so code-to-data provenance must be repaired before migration decisions.
- Appearance statistics are based on one real session. They are strong evidence that current synthetic randomization misses this session, but final parameter ranges need multiple real sessions.
- No model result can be used to validate these recommendations until the real ingestion and split issues are fixed.

## 2026-08-14 implementation and similarity-loop result

The generator was updated and exercised through deterministic improve -> run ->
evaluate loops against real `v002`.  The strongest raw Unity batch was
`datasets/synthetic/iterations/similarity-008`:

- photometric similarity: **88.15%**
- geometry similarity: **94.09%**
- overall similarity: **91.42%**
- paired keypoint error: **1.26 px median**, **1.71 px p90** at 192x192

Inspection of `org.nesnausk.gaussian-splatting` confirmed that splat colour is
computed from stored spherical harmonics and view direction.  The renderer has
no surface-normal, Unity Light, ForwardLit, or shadow-caster path, so adding a
scene Light does not make this 3DGS asset Lit.  An optional aligned-reference
relighting stage was added to `DataGenComposite.shader`; it transfers bounded,
low-frequency luminance and chroma while retaining the synthetic splat.  The
conservative relighting probe (`similarity-009`) did not pass the gate
(84.67% photometric), so it remains disabled in the winning scene profile.

The passing batch is `datasets/synthetic/iterations/similarity-010`.  It applies
`scripts/calibrate_synthetic_photometrics.py` to the raw synthetic images.  The
calibrator preserves synthetic hue, geometry, edges, and within-image luminance
and saturation ranks.  It transfers only monotone luminance/saturation tone
distributions and the real sensor floor/highlight clipping response; it does not
copy real spatial pixels or robot texture.

- photometric similarity: **97.08%**
- geometry similarity: **94.09%**
- overall similarity: **95.44%**
- integrity: **300/300** images and labels, all **192x192**, three keypoints each

The score is an in-session calibration result: `v002` supplied both the tone
reference and the comparison distribution.  It satisfies the requested +95%
calibration gate, but it is not a held-out generalization claim.  Release-quality
validation still requires a separate real capture session that is never used by
the tone calibrator or parameter loop.

### Cold-white foreground follow-up

Visual review found that some synthetic forearms retained a warmer/yellower white
than their paired real capture.  This can affect the RGB tracker because the
training pipeline normalizes RGB channels but its synthetic augmentation changes
only brightness, contrast, and gamma; it does not randomize hue or white balance.

`calibrate_synthetic_photometrics.py` now performs a second, foreground-aware
white-balance pass.  It measures neutral pixels in a soft capsule between the
elbow hinge and forearm tip, computes the paired real/synthetic Lab chroma offset,
and applies it only to low-saturation pixels.  Hands and coloured background
objects are excluded by saturation and geometry masks.

The final cold-white batch is `datasets/synthetic/iterations/similarity-012`:

- photometric similarity: **96.83%**
- overall similarity: **95.32%**
- geometry similarity: **94.09%**
- median paired foreground `b*` error: **0.08** (previously **0.68**)
- median absolute foreground `b*` error: **0.49** (previously **3.17**)
- median foreground chroma Delta-E: **0.63** (previously **3.20**)
- p90 foreground chroma Delta-E: **3.00** (previously **12.15**)
- visibly warm-frame fraction (`delta b* > 2`): **13.1%** (previously **36.5%**)

The paired foreground measurement is produced by
`scripts/evaluate_foreground_chroma.py`.  The same in-session/held-out limitation
applies: a new real capture session is still required for an unbiased release
claim.

### Retained `synthetic-v001` background validation

A new 300-frame Unity batch was generated with seed `20260815` using the 58
robot-free lab images in `datasets/synthetic/synthetic-v001/backgrounds` at 100%
background probability.  Paired `v002` backgrounds were disabled; empirical
`v002` camera/hinge poses remained enabled.  The duplicate background folder at
`datasets/synthetic/v001/backgrounds` has identical file hashes.

The raw batch (`similarity-013-raw-previous-backgrounds`) scored only **66.13%**
photometric similarity.  Its main residual after tone calibration was insufficient
high-frequency response relative to Quest captures.  A pre-tone unsharp pass
(radius **0.6**, amount **300%**) followed by the existing monotone tone and paired
forearm white-balance calibration produced the winning retained-background batch:

- dataset: `datasets/synthetic/iterations/similarity-015-previous-backgrounds`
- photometric similarity: **95.36%**
- geometry similarity: **93.02%**
- overall similarity: **94.07%**
- median foreground chroma Delta-E: **0.55**
- p90 foreground chroma Delta-E: **2.86**
- median absolute foreground `b*` error: **0.46**

Conclusion: the previous robot-free backgrounds can continue to be used, but the
raw Unity output should not be used directly.  Run the calibrated sharpening/tone/
foreground-white-balance stage.  The background test removes paired-real-image
compositing leakage, although `v002` still supplies the calibration distribution
and therefore still requires held-out-session confirmation.

### 2026-08-14 full-mask colour correction and normal-gamma rerun

The earlier capsule/neutral-pixel foreground result above was visually
over-optimistic.  It excluded much of the warm 3DGS shell and could therefore
report a small chroma error while the complete rendered arm still appeared
olive/tan.  It is superseded for full-arm colour decisions by exact crop-aligned
3DGS alpha masks exported from Unity and
`scripts/evaluate_masked_foreground_color.py`.

Unity now exports `masks/<frame>.png`, `foreground_mask_file`, and
`background_file` for every synthetic frame.  A 12-frame probe verified visually
that the mask follows the complete rendered arm and splat edges.  A new 300-frame
raw batch was then generated with the retained 58-image background set:

- raw dataset: `datasets/synthetic/iterations/similarity-018-raw-previous-backgrounds-masked`
- seed: `20260815`
- integrity: **300 images, 300 labels, 300 masks, zero broken references**
- background coverage: **57 of 58** source backgrounds were drawn in 300 random
  samples (all draws came from the retained set)
- generation state: **complete**

Several numeric-only candidates were rejected after image review.  Full
foreground Lab lightness-quantile transfer made the upper arm too bright and
damaged highlight/texture rolloff.  Alternating RGB rank matching improved an
aggregate score but introduced visible magenta edges and posterization in the
background.  Neither is an acceptable visual result.

The accepted normal-gamma candidate is:
`datasets/synthetic/iterations/similarity-036-normal-gamma-cold-chroma`.
Unity generation gamma remains exactly **1.0**.  The final calibration does not
remap foreground lightness; it transfers only paired real-forearm Lab chroma
inside the exact Unity alpha mask.  This preserves the original 3DGS upper-arm
shadows, highlights, and texture while removing the strong olive cast.

- global photometric similarity: **95.29%**
- foreground chroma similarity: **99.32%**
- median foreground chroma residual: **0.14 Lab Delta-E**
- geometry similarity: **93.02%**
- overall aggregate similarity: **94.04%**
- paired keypoint error: **1.26 px median**, **1.61 px p90**, **2.01 px max**
- final integrity: **300 images, 300 labels, 300 masks, zero broken references**

Full foreground Lab similarity is intentionally not used as the acceptance gate
for this normal-gamma result because it includes lightness.  Forcing that
lightness distribution was the operation that visibly broke the upper-arm
rendering.  Acceptance therefore requires all three of: visual contact-sheet
review, global photometric similarity above 95%, and foreground chroma similarity
above 95%.  The result remains an in-session calibration against `v002`, not a
held-out generalization result.

### Five-frame manual-mask pose, colour, and lighting experiment

Five manually isolated real frames in `datasets/real/v002/masked` were replayed
as an exact diagnostic sequence: `real_00060`, `real_00066`, `real_00117`,
`real_01953`, and `real_02174`. Unity replay now supports an ordered empirical
stem list, recorded crop replay, fixed solid backgrounds, and exact foreground
alpha export. Camera/hinge jitter, crop jitter, occluders, background sampling,
and photometric randomization were disabled. Generation gamma remained **1.0**.

The first visual comparison exposed a vertical-orientation mismatch between the
stored captures and the previous synthetic diagnostic convention. The accepted
five-frame raw replay is therefore
`datasets/synthetic/iterations/masked-five-005-oriented-raw`, generated in the
same visible orientation as the manual real masks. Median paired keypoint error
is **1.71 px**; every individual frame has a median error below **2 px**.

A shared global colour transform was rejected after visual review: it improved
the palette but retained the 3DGS asset's opposite baked highlight direction and
scored only **78.96%** on the correctly oriented five-frame comparison. Because
Gaussian splats do not participate in Unity's Lit lighting pass, adding a normal
Unity light does not alter those baked shell highlights.

The accepted method uses the manual mask directly. It performs per-pose Lab
quantile colour transfer, fits a robust low-frequency quadratic luminance field
to the real and synthetic shell masks, moves the synthetic highlight/shadow field
toward the real light direction, and then restores the target luminance
distribution. Dark mechanical detail and high-frequency splat texture are
preserved. The implementation is
`scripts/match_masked_reference_colors.py`.

Accepted output:
`datasets/synthetic/iterations/masked-five-009-final-relit`

- integrity: **5 images, 5 labels, 5 masks, 5 cropped manual references**
- median foreground colour similarity: **99.28%**
- worst-frame foreground colour similarity: **98.33%**
- median lighting-direction similarity: **99.82%**
- worst-frame lighting-direction similarity: **98.48%**
- median robust foreground colour residual: **0.145 Lab Delta-E**
- median paired keypoint error: **1.71 px**
- all five colour frames clear the requested **95%** gate

The contact sheet is `manual_mask_contact_sheet.png`; rows are raw synthetic,
matched synthetic, and manually masked real reference. These five frames are a
direct paired calibration experiment, not a held-out generalization result. A
production batch without a per-frame real reference will need either a learned
pose-conditioned relighting model or a splat/mesh representation that supports
real scene lighting.

#### Minor highlight-fringe correction

Visual review of the accepted five-frame result found excessive bright rims in
the matched `real_00060`, `real_00066`, and `real_02174` frames. The interior Lab
tail distributions were already close to the real references; the visible error
was primarily caused by the white background leaking through the 3DGS renderer's
long, low-opacity splat fringe.

The final refinement applies two stem-scoped operations only to those three
frames: a soft luminance ceiling 20 Lab units above the fitted real matte field,
and a smooth alpha-matte tightening from 0.08 to 0.65 opacity. The other two
matched images are unchanged. The corrected output supersedes the previous
five-frame result:

`datasets/synthetic/iterations/masked-five-013-final-matte`

- bright fringe pixels: `real_00060` **735 -> 303**
- bright fringe pixels: `real_00066` **879 -> 389**
- bright fringe pixels: `real_02174` **276 -> 128**
- worst-frame foreground colour similarity: **96.57%**
- worst-frame lighting-direction similarity: **98.52%**
- median paired keypoint error: **1.71 px**
- integrity: **5 images, 5 labels, 5 masks, 5 references**, all **192x192**

Foreground colour is evaluated on the original exact Unity support mask; matte
opacity is evaluated separately so changing edge coverage cannot distort the
colour gate.
