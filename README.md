# Reprojection-Based Hinge Estimation with 3D Gaussian Splatting Self-Supervision for Markerless Tracking of a Haptic Robotic Trainer

This repository contains the research artifact, codebases, trained neural network models, and evaluation suites for reprojection-based hinge estimation and markerless, on-device tracking of a haptic robotic trainer in Mixed Reality, developed for Meta Quest 3 and submitted to **IEEE VR 2027**. The project enables real-time 3D pose and hinge-angle estimation with interactive guidance during neurological examination task training, coupling lightweight deep neural network keypoint estimators with on-device 3D Gaussian Splatting rendering, and using 3DGS-rendered captures as the supervision source for synthetic pre-training.

---

## IEEE VR 2027 Supplemental Materials

For an extensive review of the methodology, process walkthrough, demonstration videos, 3D point cloud geometries, trained models, and diagnostic reports, please see the master supplemental document:

👉 **[Master Supplemental Materials Guide (SUPPLEMENTAL_MATERIALS.md)](SUPPLEMENTAL_MATERIALS.md)**

### Supplemental Materials Directory Index
- **`supplemental_materials/videos/`**: Demonstration videos for on-device Quest 3 vision tracking and BLE ground-truth sensor synchronization ([Videos README](supplemental_materials/videos/README.md)).
- **`supplemental_materials/ply_models/`**: Full 3D photogrammetric reference scan [`robot_arm_whole.ply`](supplemental_materials/ply_models/robot_arm_whole.ply) ([Geometry README](supplemental_materials/ply_models/README.md)).
- **`supplemental_materials/models/`**: Deployed ONNX models with verified cryptographic SHA256 provenance receipts ([Models README](supplemental_materials/models/README.md)).

---

## Repository Structure

The repository is organized into two primary subprojects:

1. **[`Unity MR Neuro Exam Project/`](Unity%20MR%20Neuro%20Exam%20Project)**: The Unity MR application built with **Unity 6 (6000.3.16f1)** for Meta Quest 3.
   - **Key Scenes**:
     - `Assets/Scenes/MR Trainer 3DGS.unity`: Interactive runtime mixed reality neuro exam training experience with 3D Gaussian Splatting and real-time forearm tracking.
     - `Assets/Scenes/MR Trainer 3DGS RobotDataset Generation 1.unity`: Synthetic dataset generation and calibration scene used to produce photorealistic synthetic training pairs with 3DGS forearm/upper-arm representations.
   - **Embedded Packages**: Includes `org.nesnausk.gaussian-splatting` for high-performance Gaussian splat rendering in URP / OpenXR.
   - **Models**: ONNX model deployments with strict provenance verification located in `Assets/Training/`.
   - **Documentation**: Technical reports are not included in this artifact; see the ML diagnostics under `RobotKeypointTraining/`.

2. **[`RobotKeypointTraining/`](RobotKeypointTraining)**: PyTorch keypoint training, dataset pipeline, domain adaptation, and ONNX export toolchain.
   - **Core Training Runs**:
     - [`synth_012/`](RobotKeypointTraining/synth_012): Baseline synthetic pre-training run on domain-randomized synthetic 3DGS captures. Synthetic validation PCK@5 = 95.35%; this run was never scored against the real holdout (`real_holdout_pck5` is recorded as SKIP in its [`evaluation.md`](RobotKeypointTraining/synth_012/evaluation.md)).
     - [`ft_012_2026-08-29/`](RobotKeypointTraining/ft_012_2026-08-29): Final fine-tuning run with real-image domain adaptation, achieving **91.94% PCK@5** on the frozen real Quest 3 holdout. Gate record and per-keypoint breakdown in [`evaluation.md`](RobotKeypointTraining/ft_012_2026-08-29/ft_012/evaluation.md); raw values in [`metrics.json`](RobotKeypointTraining/ft_012_2026-08-29/ft_012/metrics.json).
     - [`ft_012_with_angle_2026-08-29/`](RobotKeypointTraining/ft_012_with_angle_2026-08-29): Angle-enabled ONNX re-export of the run above, with its SHA256 provenance manifest. Deployment artifacts only — not a separate training evaluation.
   - **Tooling**: Comprehensive scripts under `scripts/` for data loading, model definition, training, evaluation, and ONNX export.
   - **Documentation**: 4 in-depth diagnostic and training guides.

---

## Data Availability

Raw image payloads (tens of thousands of synthetic and real capture PNG frames, totaling >30 GB) have been excluded from this repository to maintain a lightweight, distributable artifact footprint. Complete dataset structures, splits, calibration records, and metadata are fully preserved and described by the retained JSON manifests under `RobotKeypointTraining/datasets/` (e.g., `datasets/real/v001/`, `v002/`, `v003/`, and `datasets/synthetic/`).

---

## Large Files (Git LFS)

This repository uses [Git LFS](https://git-lfs.com) for models, videos, point
clouds and Gaussian splat binaries (`.onnx`, `.pth`, `.pt`, `.mp4`, `.mov`,
`.avi`, `.ply`, `.obj`, `.fbx`, `.bytes`). Install Git LFS before cloning,
otherwise these files arrive as text pointers:

```bash
git lfs install
git clone <repository-url>
```

If you have already cloned without LFS, run `git lfs pull` inside the clone.

---

## Citation and License

Citation metadata is provided in [`CITATION.cff`](CITATION.cff).

Original work in this repository is released under the MIT License
([`LICENSE`](LICENSE)). Third-party Unity packages and art assets bundled in
the Unity project remain under their own licenses — see
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
