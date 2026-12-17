# Reprojection-Based Hinge Estimation with 3D Gaussian Splatting Self-Supervision for Markerless Tracking of a Haptic Robotic Trainer

Research artifact for markerless, on-device tracking of a haptic robotic limb in mixed reality on a Meta Quest 3. A lightweight multi-task network estimates keypoints and the joint angle from the headset's passthrough camera. It is trained on renders of the same 3D Gaussian Splatting (3DGS) asset that the app displays, then fine-tuned on real frames labelled automatically from a Bluetooth (BLE) angle sensor. Submitted to **IEEE VR 2027**; author details are withheld for double-blind review.

**State of this artifact: December 2026.** It replaces the August 2026 release. The robot arm, datasets, network, inference engine and evaluation protocol all changed in between, so results from the two releases are not comparable.

## Results at a glance

| What was measured | Result |
| :--- | :--- |
| Joint-angle error on the real arm, live, against BLE (`ft_016`, 646 accepted detections) | **5.7° MAE**, 88% of detections accepted |
| Joint-angle error on the frozen real test split (`ft_016`, n = 290) | **5.68° MAE** |
| Keypoints on the same split | 79.43% PCK@5, **below** the project's 0.90 gate |
| Detector time on the headset | about 24 ms (`ft_016`), 9 ms (`ft_017`), 7 ms (`ft_018`) |
| Camera capture to result on the headset | about 60 ms median |

Definitions, full tables and limitations are in **[SUPPLEMENTAL_MATERIALS.md](SUPPLEMENTAL_MATERIALS.md)**.

## Repository structure

- **[`Unity MR Neuro Exam Project/`](Unity%20MR%20Neuro%20Exam%20Project)**: the Quest 3 application, Unity 6 (6000.3.16f1).
  - `Assets/Scenes/MR Trainer 3DGS.unity`: runtime scene with the arm, the leg and the full tracking pipeline.
  - `Assets/Scenes/MR Trainer 3DGS RobotDataset Generation 1.unity` and `MR Trainer 3DGS Leg Dataset Generation.unity`: synthetic dataset generation.
  - `Assets/Scenes/Experiment/Experiment Arm Display.unity`: on-screen arm for the headset test rig.
  - `Tools/QuestInference/engine/`: source of qinfer, the Vulkan inference engine. `Tools/ExperimentRig/`: the test rig.
  - `docs/`: measurement reports behind the on-device numbers.
- **[`RobotKeypointTraining/`](RobotKeypointTraining)**: PyTorch training, evaluation, distillation and ONNX export, the run records of `ft_016`, `ft_017` and `ft_018`, and a headless Python dataset generator.
- **[`supplemental_materials/`](supplemental_materials)**: the four deployed [models](supplemental_materials/models/README.md), plus [videos](supplemental_materials/videos/README.md) and a [point cloud](supplemental_materials/ply_models/README.md) from the August 2026 system.

## What is not included

- **The Virtual Patient scene.** The shipped application runs in a scene with a licensed avatar and room art that cannot be redistributed. See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
- **Dataset images and labels**, because of their size. Manifests, split descriptions and ingest records are under `RobotKeypointTraining/datasets/`.
- **PyTorch checkpoints.** The ONNX exports are included.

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
