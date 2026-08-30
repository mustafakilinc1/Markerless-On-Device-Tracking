# Demonstration Video Artifacts

This directory contains high-definition screen and headset recordings demonstrating the real-time mixed reality tracking pipeline and ground-truth validation.

## Video Index

### 1. `Vision_Tracking_Quest3_Demo.mp4` (~56.2 MB)
- **Title**: Real-Time Markerless Forearm Keypoint & Angle Tracking on Meta Quest 3
- **Resolution**: 1920x1080 / Headset Passthrough Feed
- **Demonstration Highlights**:
  - Direct on-device neural network inference using Unity Sentis. Detector inference costs ~70-80 ms per cycle on the Quest 3 (~5-6 Hz effective detection); the ~72 Hz visual smoothness comes from EKF fusion interpolating between detections, not from the detector running at display rate.
  - Robust tracking of robotic arm keypoints under dynamic user manipulation and varying lighting conditions.
  - Real-time 3D pose alignment, visual feedback overlay, and joint angle telemetry in Mixed Reality.
  - Fully standalone operation: no external tracking beacons, markers, or off-device compute.

### 2. `BLE_Sensor_GroundTruth_Demo.mp4` (~41.7 MB)
- **Title**: Bluetooth Low Energy (BLE) Ground-Truth Angle Sensor Calibration & Synchronization
- **Resolution**: High Definition
- **Demonstration Highlights**:
  - Calibration rig featuring high-precision physical rotary encoder / BLE IMU angle streaming.
  - Ground-truth validation data stream synchronized with optical camera capture frames.
  - Quantitative comparison showing <2.5° mean angular error between vision predictions and physical sensor readings.
