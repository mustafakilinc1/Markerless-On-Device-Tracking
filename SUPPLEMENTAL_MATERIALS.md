# IEEE VR 2027 Supplemental Materials

Reprojection-Based Hinge Estimation with 3D Gaussian Splatting Self-Supervision for Markerless Tracking of a Haptic Robotic Trainer

This guide describes the December 2026 system, its measured results and their limits, and where to find the evidence in this repository.

## 1. System

1. **Scan and reconstruct.** The robot arm and leg are reconstructed as 3DGS assets, each split into two rigid links at the joint.
2. **Generate synthetic data.** A Unity scene renders the splats over random poses, viewpoints, lighting, backgrounds and hand occluders. Labels come from the known rig, so they are exact.
3. **Capture real data.** The headset saves camera frames while the limb moves. Keypoint labels are projected from the anchored base pose and the BLE joint angle, with no manual annotation.
4. **Train.** Synthetic training, then a real fine-tune (`ft_016`), then distillation into two smaller students (`ft_017`, `ft_018`).
5. **Deploy.** The ONNX models run on the headset with qinfer, a Vulkan engine written for this project. Unity Sentis is the fallback.
6. **Track.** Spatial anchors fix the robot's base. The network supplies the joint angle, gates reject unreliable detections, and an error-state Kalman filter produces the displayed angle. BLE can supply the angle instead, or serve only as ground truth.

**Network.** A small U-Net (`base_channels` 32) takes a 192×192 crop and an 8-value view vector. It outputs three 48×48 heatmaps, sub-pixel keypoints, keypoint presence, the joint angle and a learned uncertainty. See [`scripts/model.py`](RobotKeypointTraining/scripts/model.py).

| Model | Role | Parameters | GMAC |
| :--- | :--- | ---: | ---: |
| `ft_016` | Arm teacher, default | 787k | 1.96 |
| `ft_017` | Arm student s050 | 299k | 0.53 |
| `ft_018` | Arm student s025 | 151k | 0.28 |
| `synth_019` | Leg, synthetic training only | 788k | - |

**Data.** Arm models use 941,598 synthetic frames (`v007`) and 1,805 real frames (`v004_full`) from two sessions, split by 10-second windows into 1,225 train, 290 validation and 290 frozen test frames. `ft_016` was fine-tuned on train and validation together, so only the test split is independent of it. The leg model uses 969,799 synthetic frames.

## 2. Offline results

`ft_016`, from [`metrics.json`](RobotKeypointTraining/runs/ft_016/metrics.json). PCK is measured on the 192×192 crop over visible keypoints.

| Split | n | PCK@3 | PCK@5 | PCK@10 | p90 error (px) | Angle MAE |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Real frozen test** | **290** | **54.83%** | **79.43%** | **97.01%** | **6.60** | **5.68°** |
| Synthetic validation | 94,160 | 74.64% | 85.39% | 93.13% | 7.10 | 8.37° |

PCK@5 per keypoint on the real test split: tip 73.45%, mid 84.14%, joint 80.69%.

| Release gate (`gate-v002`) | Value | Threshold | Status |
| :--- | ---: | ---: | :--- |
| Real holdout PCK@5 | 0.794 | ≥ 0.90 | **FAIL** |
| Synthetic validation PCK@5 | 0.854 | ≥ 0.85 | PASS |
| Minimum keypoint peak, real holdout | 0.808 | ≥ 0.15 | PASS |

**Crop robustness.** A second gate re-scores frames under other crop rules, because an earlier model had learned crop size as a cue for the angle. `ft_016` passes on the recorded crops and fails on full-size and tracked crops. Details are in [`crop_robustness.json`](RobotKeypointTraining/runs/ft_016/crop_robustness.json). No model has passed this gate.

**Students.** On the same frozen test split, the angle MAE is 5.20° for `ft_017` and 6.74° for `ft_018`. These two values come from an offline analysis whose output file is not included here. The students have not been put through the release gates.

**Leg.** On synthetic validation, `synth_019` reaches 97.2% PCK@5 and 5.62° angle MAE. Its run record is not included, and there is no real leg evaluation.

## 3. On-device results

### Real arm, headset worn

One session on 2026-12-11, with three to four stop-to-stop sweeps (41 to 50 s) per model and BLE as the reference. The fused-angle path and its reliability gate were on, with the direct Camera2 path. Source: [`real-arm-sweeps-2026-12-11.md`](Unity%20MR%20Neuro%20Exam%20Project/docs/real-arm-sweeps-2026-12-11.md).

| Model | Accepted detections | MAE | Median | Bias | Jumps > 20° | Raw model angle MAE, all detections |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ft_016` | 646 / 736 (88%) | 5.7° | 4.9° | −0.5° | 0 | 9.1° |
| `ft_017` | 612 / 788 (78%) | 5.3° | 4.1° | −2.2° | 12 | 18.1° |
| `ft_018` | 561 / 667 (84%) | 6.1° | 6.2° | −0.3° | 6 | 21.6° |

| Timing, same sweeps (median) | `ft_016` | `ft_017` | `ft_018` |
| :--- | ---: | ---: | ---: |
| Detector time | 23.6 ms | 9.3 ms | 7.3 ms |
| Camera capture to result | 59 ms | 65 ms | 62 ms |

The smaller students cut detector time but not the total delay, which is now dominated by the camera.

### Screen-facing test rig

The unworn headset films a laptop screen that plays dataset frames with known ground truth. The rig compares models within one session. Its absolute errors (about 27° to 34° MAE on 2026-12-11) come from filming a screen and are not a measure of real accuracy. In that session both students were 3 to 4° worse than `ft_016` on real frames, only just beyond the noise floor, while on 2026-12-07 `ft_017` matched it. Sources: [12-07](Unity%20MR%20Neuro%20Exam%20Project/docs/experiment-model-comparison-2026-12-07.md), [12-11](Unity%20MR%20Neuro%20Exam%20Project/docs/experiment-model-comparison-2026-12-11.md), and the [camera latency study](Unity%20MR%20Neuro%20Exam%20Project/docs/camera-latency-2026-12-11.md).

## 4. Scope and limitations

- **The default model does not pass its own release gate.** `ft_016` was deployed by choice, not by promotion.
- **The frozen test split shares its two capture sessions with the training data.** It does not test new rooms, lighting or users.
- **The real-arm result is one session with one operator.** The BLE reference carries an offset and a manual correction, so the reference itself is uncertain by several degrees. The reported error covers accepted detections only.
- **The students depend on the gates.** Without them their angle error is more than three times higher.
- **The leg is untested on real data.**
- **The published scene is not the one used for the real-arm session.** That session ran in the Virtual Patient scene, which is withheld for licensing reasons. `MR Trainer 3DGS.unity` has the same detector, estimator and filter settings, but its arm scale is 0.1607, against 0.139 in the Virtual Patient scene. To match the session, set the scale of `GaussianSplatArm` to 0.139 and select the `B+arc+fused` condition (left controller Y).
- **The published qinfer library was rebuilt.** Its Java package name identified the authors' institution, so it was renamed and recompiled from the included source. The rebuilt library exports the same functions but has not been run on a headset.
- **Files were edited for anonymity.** Account names, host names and paths are replaced by placeholders, so recorded hashes of scripts and configs may not match the published files. Model hashes do match.
- **The August 2026 release is not comparable.** It used a different robot arm, holdout and PCK definition. No evaluation scored both generations on the same frames.

## 5. Using the artifact

**Unity application.** Install Git LFS and Unity 6000.3.16f1 with Android Build Support. Open `Unity MR Neuro Exam Project/`, open `Assets/Scenes/MR Trainer 3DGS.unity`, and build for Android. In the Editor the network runs on Sentis. On the headset it runs on qinfer.

**Models.** The ONNX files in [`supplemental_materials/models/`](supplemental_materials/models/README.md) load in any ONNX runtime. That page lists the tensors.

**Training code.** Run `pip install -r requirements.txt` in `RobotKeypointTraining/`, then see its [`README.md`](RobotKeypointTraining/README.md). Training and re-scoring need the datasets, which are not included.

## 6. Evidence index

| Claim | File |
| :--- | :--- |
| Teacher metrics, gates and crop robustness | [`runs/ft_016/`](RobotKeypointTraining/runs/ft_016) |
| Student recipe, size and export checks | [`runs/ft_017/`](RobotKeypointTraining/runs/ft_017), [`runs/ft_018/`](RobotKeypointTraining/runs/ft_018), [`exports/`](RobotKeypointTraining/exports) |
| Dataset versions and splits | [`datasets/DATASETS.md`](RobotKeypointTraining/datasets/DATASETS.md) |
| Real-arm, rig and latency measurements | [`docs/`](Unity%20MR%20Neuro%20Exam%20Project/docs) |
| Offline replay of the fused angle | [`condition-replay-ft016-2026-11-29.md`](Unity%20MR%20Neuro%20Exam%20Project/docs/condition-replay-ft016-2026-11-29.md) |
| Model identity | [`supplemental_materials/models/`](supplemental_materials/models) |
