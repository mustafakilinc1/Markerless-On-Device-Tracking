# Demonstration Video Artifacts

> **Recorded in August 2026, with an earlier model, robot arm and inference engine.** The videos illustrate the interaction and the sensor setup. They do not show the December 2026 system, and no result in this artifact is measured from them. Current numbers are in [`SUPPLEMENTAL_MATERIALS.md`](../../SUPPLEMENTAL_MATERIALS.md).

This directory contains high-definition screen and headset recordings demonstrating the real-time mixed reality tracking pipeline and ground-truth validation.

## Video Index

### 1. `Vision_Tracking_Quest3_Demo.mp4` (~56.2 MB)
- **Title**: Real-Time Markerless Forearm Keypoint & Angle Tracking on Meta Quest 3
- **Resolution**: 1920x1080 / Headset Passthrough Feed
- **Demonstration Highlights**:
  - Direct on-device neural network inference using Unity Sentis, the engine used at the time. The visual smoothness comes from EKF fusion interpolating between detections.
  - Robust tracking of robotic arm keypoints under dynamic user manipulation and varying lighting conditions.
  - Real-time 3D pose alignment, visual feedback overlay, and joint angle telemetry in Mixed Reality.
  - Fully standalone operation: no external tracking beacons, markers, or off-device compute.

### 2. `BLE_Sensor_GroundTruth_Demo.mp4` (~41.7 MB)
- **Title**: Bluetooth Low Energy (BLE) Ground-Truth Angle Sensor Calibration & Synchronization
- **Resolution**: High Definition
- **Demonstration Highlights**:
  - Calibration rig featuring high-precision physical rotary encoder / BLE IMU angle streaming.
  - Ground-truth validation data stream synchronized with optical camera capture frames.
  - Side-by-side view of vision predictions and physical sensor readings.
