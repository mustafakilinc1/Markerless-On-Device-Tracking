# 3D Point Cloud & Mesh Geometry Specification

> **This scan shows the earlier robot arm.** The December 2026 models use a newer arm, whose splats are in `Assets/GaussianAssets/final_robot/` (runtime) and `final_robot_clean/` (dataset generation), and a leg, in `leg_robot_q/` and `leg_robot/`.

This directory contains the reference 3D surface scan and coordinate geometry of the robotic examination arm apparatus used in this research.

## Files

- **`robot_arm_whole.ply`** (~18.8 MB):
  - **Description**: Full 3D photogrammetric point cloud and surface geometry of the robotic forearm and upper-arm testing apparatus.
  - **Format**: Polygon File Format (PLY), Binary Little Endian format.
  - **Coordinates**: Metric units (meters), aligned with the baseline CAD articulation model.
  - **Key Landmark Annotations**:
    - `p0`: Base hinge / Shoulder anchor
    - `p1`: Elbow articulation hinge axis (rotation center)
    - `p2`: Forearm distal end / Wrist tip landmark

## Integration in Pipeline

1. **Photogrammetry & Gaussian Splatting**:
   The PLY point cloud served as the geometric initialization and bounding volume for 3D Gaussian Splatting (3DGS) training, producing the runtime assets of the earlier system.

2. **Synthetic Training Data Synthesis**:
   The reconstructed Gaussian models were loaded into Unity 6 to generate thousands of domain-randomized synthetic camera captures with exact 2D projection keypoint labels.
