# IEEE VR 2027 Supplemental Materials: Reprojection-Based Hinge Estimation with 3D Gaussian Splatting Self-Supervision for Markerless Tracking of a Haptic Robotic Trainer

---

## Executive Summary

This document serves as the master **Supplemental Materials & Reproducibility Guide** for our submission to **IEEE VR 2027**. It details the research artifacts, 3D photogrammetric geometries, demonstration videos, neural network architectures, trained models, source code, and comprehensive diagnostic reports demonstrating our reprojection-based hinge estimation and markerless on-device tracking pipeline for a haptic robotic trainer in Mixed Reality (MR) neurological examination training.

### Core Scientific Contributions Demonstrated
1. **Photorealistic 3D Gaussian Splatting (3DGS) Representation**: Real-time rendering of physical examination apparatus on standalone headsets (Meta Quest 3).
2. **Unity-Based Synthetic Data Generation Pipeline**: Domain-randomized multi-view synthetic dataset generation bridging the reality gap for keypoint estimation.
3. **Physical BLE Ground-Truth Synchronization**: Hardware synchronization between Bluetooth Low Energy (BLE) angle sensors and headset vision frames.
4. **Lightweight Multi-Task CNN Pose & Hinge Angle Estimator**: Real-time on-device neural network inference (Unity Sentis) achieving **91.94% PCK@5** on real Quest 3 holdout captures.
5. **Cryptographic Model Provenance Verification**: Strict SHA256 cryptographic chaining between training checkpoints, ONNX exports, and runtime deployments.

---

## Artifact Index & Directory Mapping

```
Markerless On-Device Tracking/
├── SUPPLEMENTAL_MATERIALS.md                 <-- (This Document) Master IEEE VR Supplemental Guide
├── README.md                                 <-- Project overview & setup instructions
├── robot_arm_whole.ply                       <-- Raw 3D point cloud / surface mesh scan (18.8 MB)
│
├── supplemental_materials/                   <-- Dedicated supplemental package
│   ├── videos/                               <-- Demonstration videos
│   │   ├── Vision_Tracking_Quest3_Demo.mp4   <-- Real-time MR tracking on Quest 3 (56.2 MB)
│   │   ├── BLE_Sensor_GroundTruth_Demo.mp4   <-- Physical sensor synchronization demo (41.7 MB)
│   │   └── README.md                         <-- Video documentation & timestamps
│   ├── ply_models/                           <-- 3D Geometries
│   │   ├── robot_arm_whole.ply               <-- 3D reference scan
│   │   └── README.md                         <-- Coordinate systems & landmark specs
│   └── models/                               <-- Trained ONNX models & Provenance
│       ├── ft_model.onnx                     <-- Fine-tuned keypoint + angle model (3.15 MB)
│       ├── ft_model_provenance.json          <-- Cryptographic verification receipt
│       ├── rawftmodel.onnx                   <-- Raw output ONNX model (3.16 MB)
│       ├── rawftmodel_provenance.json        <-- Provenance receipt
│       └── README.md                         <-- Model input/output tensor specifications
│
├── Unity MR Neuro Exam Project/              <-- Full Unity 6 (6000.3.16f1) MR Source Code
│   ├── Assets/
│   │   ├── GaussianAssets/robot/             <-- 3D Gaussian Splatting assets (.bytes, .asset)
│   │   ├── Scenes/                           <-- Runtime MR & Synthetic Generation Scenes
│   │   ├── Scripts/                          <-- Tracking, Sentis inference, & UI scripts
│   │   └── Training/                         <-- Deployed ONNX checkpoints & manifests
│   └── Packages/                             <-- Custom & embedded packages (org.nesnausk.gaussian-splatting)
│
└── RobotKeypointTraining/                    <-- PyTorch ML Training & Evaluation Codebase
    ├── configs/                              <-- Training & fine-tuning YAML configurations
    ├── datasets/                             <-- Dataset manifests, splits, & calibration records
    ├── scripts/                              <-- Training, evaluation, loss, & export code
    ├── synth_012/                            <-- Baseline synthetic training run & checkpoints (.pth)
    ├── ft_012_with_angle_2026-08-29/         <-- Final fine-tuned angle-enabled run & artifacts
    ├── DATASET_DOMAIN_GAP_DIAGNOSTIC.md      <-- Domain gap & augmentation diagnostic
    ├── TRAINING_DIAGNOSTIC.md                <-- Training dynamics & convergence report
    ├── synthetic-real-dataset-generation-diagnostic.md <-- In-depth dataset generation analysis
    └── CLUSTER_TRAINING_GUIDE.md             <-- HPC cluster execution & Slurm scripts
```

---

## End-to-End Pipeline Demonstration

The complete research process consists of six interconnected phases illustrated below:

```mermaid
flowchart TD
    A["1. Photogrammetry & 3D Scanning<br/>(robot_arm_whole.ply)"] --> B["2. 3D Gaussian Splatting<br/>(forearm2 & upperarm .bytes)"]
    B --> C["3. Synthetic Dataset Generation<br/>(Unity 6 Domain Randomization)"]
    D["Physical Apparatus + BLE Sensor<br/>(Ground Truth Angle Telemetry)"] --> E["4. Real Capture Collection<br/>(Meta Quest 3 Passthrough)"]
    C --> F["5. Deep Learning Pose Estimator<br/>(PyTorch Multi-Task Heatmap + Angle CNN)"]
    E --> F
    F --> G["6. Export & Cryptographic Provenance<br/>(model.onnx + provenance.json)"]
    G --> H["7. On-Device MR Tracking<br/>(Quest 3 Sentis + 3DGS Runtime)"]
```

### Phase 1: 3D Scanning & Geometric Reference (PLY)
- **Input**: High-density photogrammetric 3D scan of the physical testing apparatus ([`robot_arm_whole.ply`](supplemental_materials/ply_models/robot_arm_whole.ply)).
- **Output**: Calibrated 3D mesh and point cloud with metric coordinate references for key articulation joints ($p_0$: Base, $p_1$: Elbow hinge, $p_2$: Forearm tip).

### Phase 2: 3D Gaussian Splatting (3DGS) Reconstruction
- **Assets**: Embedded Gaussian splat files located at [`Unity MR Neuro Exam Project/Assets/GaussianAssets/robot/`](Unity%20MR%20Neuro%20Exam%20Project/Assets/GaussianAssets/robot):
  - `forearm2.asset` + `forearm2_col.bytes`, `forearm2_pos.bytes`, `forearm2_shs.bytes`
  - `upperarm.asset` + `upperarm_col.bytes`, `upperarm_pos.bytes`, `upperarm_shs.bytes`
- **Role**: Provides photorealistic, viewpoint-dependent rendering in VR/MR and enables photorealistic synthetic scene simulation without polygonal rendering bottlenecks.

### Phase 3: Synthetic Dataset Generation & Domain Randomization
- **Unity Scene**: `Assets/Scenes/MR Trainer 3DGS RobotDataset Generation 1.unity`
- **Technique**: Procedural randomization of camera viewpoint, lighting intensity/color, background environment, and joint articulation angles ($0^\circ$ to $120^\circ$).
- **Output**: Domain-randomized paired RGB images with exact sub-pixel 2D landmark coordinates and ground-truth hinge angles.

### Phase 4: Physical Sensor Synchronization & Real Dataset Capture
- **Apparatus**: Articulated physical robotic arm equipped with a high-precision rotary encoder streaming via Bluetooth Low Energy (BLE) to the headset.
- **Demonstration**: Captured in [`BLE_Sensor_GroundTruth_Demo.mp4`](supplemental_materials/videos/BLE_Sensor_GroundTruth_Demo.mp4).
- **Dataset Structure**: Multi-session real captures recorded under varied room lighting, user hand placements, and motion speeds.

### Phase 5: Deep Learning Training & Domain Adaptation
- **Architecture**: `KeypointHeatmapNet` — a lightweight encoder–decoder U-Net (~782k parameters, `base_channels = 32`, `DoubleConv` blocks with skip connections) mapping a $192 \times 192 \times 3$ crop to dual heads. See [`scripts/model.py`](RobotKeypointTraining/scripts/model.py).
  - *Heatmap Head*: $3 \times 48 \times 48$ spatial heatmaps with sub-pixel soft-argmax keypoint extraction.
  - *Angle Regression Head*: Direct denormalized hinge angle estimation ($0^\circ - 180^\circ$).
- **Loss Function**: Combined heatmap MSE / Adaptive Wing Loss with angular MAE:
  $$\mathcal{L}_{\text{total}} = \lambda_{\text{hm}} \mathcal{L}_{\text{heatmap}} + \lambda_{\text{coord}} \mathcal{L}_{\text{coord}} + \lambda_{\text{angle}} \mathcal{L}_{\text{angle}}$$
- **Training Progression**: Synthetic pre-training (`synth_012`) followed by domain-adaptation fine-tuning on real captures (`ft_012`).

### Phase 6: ONNX Optimization & Provenance Validation
- **Deployment**: Standalone ONNX runtime deployment via Unity Sentis on Meta Quest 3 (Snapdragon XR2 Gen 2).
- **Validation Receipt**: Each model matches a strict JSON provenance manifest ([`ft_model_provenance.json`](supplemental_materials/models/ft_model_provenance.json)) verifying exact SHA256 hashes:
  - `source_weights_sha256`: `8079e23402f0b333`
  - `onnx_sha256`: `26d2a4a686ce7f71`

### Phase 7: Real-Time Mixed Reality Evaluation
- **Demonstration**: Captured in [`Vision_Tracking_Quest3_Demo.mp4`](supplemental_materials/videos/Vision_Tracking_Quest3_Demo.mp4).
- **Runtime Performance** — measured on device during headset profiling
  sessions. The profiling logs and the full Unity technical reports are **not
  included** in this artifact, so the figures below are stated without an
  accompanying in-repo source record:
  - Detector inference, on device: $\approx 70\text{–}80\text{ ms}$ per cycle on the
    Adreno 740, which shares the GPU with stereo splat rendering. Model size is
    bounded by this budget, not by training resources.
  - Detector inference, Unity Editor: $\approx 12\text{ ms}$ steady state
    ($\approx 1.9\text{ s}$ first inference, GPU warm-up). This desktop figure is
    reported separately and should not be read as on-device latency.
  - Effective detection rate: $\approx 5\text{–}6\text{ Hz}$, against passthrough
    capture requested at 10 Hz. Capture rate saturates detector throughput;
    higher capture rates yield no additional detections.
  - Application render loop: $\approx 72\text{ Hz}$ sustained, with EKF fusion
    interpolating between detections. The render loop and the detection rate are
    distinct — the fused pose updates at display rate, the vision measurement
    does not.
  - Camera pose uses $\approx 25\text{ ms}$ latency back-prediction so geometry
    operates in the camera that observed the pixels.
  - Tracking Stability: qualitatively stable 3D tracking across occlusions and
    background clutter, as shown in the demonstration video. This is a
    demonstration, not a quantified stability measurement.

---

## Quantitative Evaluation Results

Every figure below is reproduced verbatim from the run records committed in this
repository. Each row links to the `metrics.json` it was read from, so any number
here can be checked against the artifact.

**Keypoint accuracy** — PCK is reported at the stated pixel radius on the 192×192
input crop. `n` is the number of evaluated samples.

| Run | Split | n | PCK@3 | PCK@5 | PCK@10 | Mean err (px) | p90 err (px) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| [`synth_012`](RobotKeypointTraining/synth_012/metrics.json) (synthetic pre-training) | synthetic val | 49,480 | 89.65% | 95.35% | 97.74% | 2.42 | 3.06 |
| [`synth_012`](RobotKeypointTraining/synth_012/metrics.json) | real holdout | — | — | *not evaluated* | — | — | — |
| [`ft_012`](RobotKeypointTraining/ft_012_2026-08-29/ft_012/metrics.json) (fine-tuned) | synthetic val | 49,480 | 86.45% | 94.47% | 97.49% | 2.74 | 3.53 |
| [`ft_012`](RobotKeypointTraining/ft_012_2026-08-29/ft_012/metrics.json) | real val | 550 | 78.61% | 93.52% | 98.06% | 2.74 | 4.36 |
| **[`ft_012`](RobotKeypointTraining/ft_012_2026-08-29/ft_012/metrics.json)** | **real holdout (frozen)** | **484** | **77.55%** | **91.94%** | **98.21%** | **2.82** | **4.42** |

**`ft_012` per-keypoint, frozen real holdout:**

| Keypoint | PCK@5 | Mean err (px) | Mean peak |
| :--- | ---: | ---: | ---: |
| K0 `forearm_tip` | 88.43% | 2.63 | 0.874 |
| K1 `forearm_mid` | 95.04% | 2.11 | 0.876 |
| K2 `elbow_hinge` | 92.36% | 3.71 | 0.800 |

**Release gates** (protocol `gate-v001`, thresholds in
[`configs/`](RobotKeypointTraining/configs)) — `ft_012` is the first fine-tune in
the project's history to clear the frozen real-holdout gate:

| Gate | Value | Threshold | Status |
| :--- | ---: | ---: | :--- |
| `real_holdout_pck5` | 0.9194 | ≥ 0.90 | **PASS** |
| `synthetic_val_pck5` | 0.9447 | ≥ 0.85 | **PASS** |
| `min_keypoint_peak` | 0.8003 | ≥ 0.15 | **PASS** |

### Scope and limitations of these results

These bound what the artifact can and cannot support, and are stated explicitly
so the numbers are not over-read:

- **No synthetic-only → real transfer delta is quantified.** `synth_012` was
  never scored against the real holdout; its `real_holdout_pck5` gate is
  recorded as `SKIP` in [`metrics.json`](RobotKeypointTraining/synth_012/metrics.json)
  and [`evaluation.md`](RobotKeypointTraining/synth_012/evaluation.md), because
  a synthetic-only run is not authorized to ship on its own. The 91.94% figure
  therefore characterizes the fine-tuned model, not the size of the sim-to-real
  gap it closed.
- **`ft_012`'s gain is confounded by two simultaneous changes.** That run
  altered both the synthetic lineage (v003-500k-calibrated → v004-raw) and the
  real dataset (v002 → v003, which corrected an anisotropic-`fy` distortion and
  a stale vertical label mirror). Prior fine-tunes `ft_002`–`ft_011` plateaued
  at 46–55% real-holdout PCK@5. The run's own
  [`evaluation.md`](RobotKeypointTraining/ft_012_2026-08-29/ft_012/evaluation.md)
  attributes the jump primarily to the real-v003 label correction and records
  the alternative explanations that were checked and ruled out.
- **Hinge-angle accuracy on real data is not measured here.** An evaluation gate
  for it exists ([`evaluation_gate_real_angle.json`](RobotKeypointTraining/configs/evaluation_gate_real_angle.json),
  threshold 8.0°), but no real-holdout angle MAE was recorded for `ft_012`. The
  only angle figures in the artifact are synthetic-validation values noted in
  the run prose (~4.2° for earlier runs, 11.1° for `synth_012`), measured under
  different datasets and split policies and therefore not directly comparable.
- **The holdout is single-session.** The frozen real holdout comprises 484
  frames drawn from the same capture corpus as training. It is disjoint from
  train and val, but it is not an independent-session or cross-subject test, so
  it does not establish generalization to new users, rooms, or lighting.
- **Runs `ft_002`–`ft_011` are not included** in this artifact; only the
  synthetic baseline and the final fine-tune are distributed.

---

## Detailed Technical & Diagnostic Documentation

For in-depth analysis of the machine learning and dataset engineering, refer to
the diagnostic reports included in this repository:
- [DATASET_DOMAIN_GAP_DIAGNOSTIC.md](RobotKeypointTraining/DATASET_DOMAIN_GAP_DIAGNOSTIC.md): Detailed diagnostic of synthetic-to-real domain gap and mitigation strategies.
- [TRAINING_DIAGNOSTIC.md](RobotKeypointTraining/TRAINING_DIAGNOSTIC.md): Training dynamics, learning rate schedules, and loss convergence curves.
- [synthetic-real-dataset-generation-diagnostic.md](RobotKeypointTraining/synthetic-real-dataset-generation-diagnostic.md): 3DGS synthetic capture calibration and quality analysis.
- [CLUSTER_TRAINING_GUIDE.md](RobotKeypointTraining/CLUSTER_TRAINING_GUIDE.md): HPC Slurm cluster training workflow and replication guide.

---

## Reproducibility & Quickstart Instructions

### 1. Inspecting 3D Point Cloud & PLY Geometry
The raw reference geometry [`robot_arm_whole.ply`](supplemental_materials/ply_models/robot_arm_whole.ply) can be opened and inspected in:
- **MeshLab / CloudCompare / Blender**: File &rarr; Import &rarr; PLY.

### 2. Running the Unity Mixed Reality Project
- **Prerequisites**: Unity Hub with **Unity 6 (6000.3.16f1)**, Android Build Support, OpenXR Plugin.
- **Steps**:
  1. Open `Unity MR Neuro Exam Project/` in Unity 6000.3.16f1.
  2. Open scene `Assets/Scenes/MR Trainer 3DGS.unity`.
  3. Press **Play** (or build APK to Meta Quest 3 via `File -> Build Settings -> Android`).

### 3. Evaluating Machine Learning Models
- **Prerequisites**: Python 3.10+, PyTorch 2.1+, ONNXRuntime.
- **Installation**:
  ```bash
  cd RobotKeypointTraining
  pip install -r requirements.txt
  ```
- **Evaluate ONNX Model on Holdout**:
  ```bash
  python scripts/evaluate.py --model ../supplemental_materials/models/ft_model.onnx --config configs/ft_012.yaml
  ```
