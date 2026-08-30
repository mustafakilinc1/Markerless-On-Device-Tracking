# Identified Problems: Vision Hinge Tracking & Keypoint Models

Comprehensive diagnostic analysis based on headset logs (`headset-log-20260825_165840.txt`, `headset-log-20260825_170428.txt`, `headset-log-20260825_171243.txt`), model provenances (`synth_007`, `synth_009`), BLE ground-truth telemetry comparisons, and the tracking runtime codebase.

---

## 1. Summary of Observed Behaviors vs. Identified Root Causes

| Observed Symptom | Primary Root Cause | Contributing Pipeline Mechanics |
| :--- | :--- | :--- |
| **Calibrated dataset stays stuck ~90°** regardless of physical arm angle | **Direct scalar angle head domain collapse**: `preferDirectModelAngle=true` completely bypasses the 2D keypoint geometric solver. The synthetic-trained scalar angle head regresses to its dataset mean/prior on real passthrough imagery. | • `angleC` confidence metric is misleadingly computed as the average of 2D heatmap peaks, masking angle head uncertainty.<br>• EKF treats collapsed direct angle as high-confidence measurement. |
| **Raw dataset finds angle, jumps, slowly recovers, jumps in loop** | **Full-view scan tile crop shifts + 2-frame EKF outlier force-acceptance loop**: The direct angle head is not translation/crop invariant. Switching between full-view tiles (0,0 vs 320,0) produces ~50°–60° step jumps. | • EKF `MaxConsecHingeRejects=1` force-accepts outliers on the 2nd frame.<br>• Velocity `_visualPredictionRate` winds up to ±120°–180°/s.<br>• Rate decays over `HingeCoastSec`, slowly drifting back until the 12-frame hold expires, restarting the loop. |
| **Severe failure on straight arm (< 35° flexion)** | **Massive positive flexion bias**: When BLE ground truth is at 8°–14° (straight arm), both models predict -34° to -65° bend (MAE > 33°–41°). | Training data distribution under-represents near-zero extension or suffers from heavy foreshortening. The scalar head has a deadband and never outputs < 25° bend. |
| **100% bypass of geometric solver** | `preferDirectModelAngle=true` takes precedence over keypoint geometry whenever `angle_degrees` output exists in ONNX. | In all 3 logs, `ONNX_DIRECT` accounted for 100% of estimates (`Reproj: 0`). Highly reliable 2D keypoints (Mid was >95% valid) were completely ignored. |
| **Spatial anchor permission & timeout failures** | `SpatialAnchorManager` fails with `FailurePermissionInsufficient` and creation timeouts. | Headset camera & spatial anchor permissions missing/untrusted; EKF has to coast on uncalibrated base poses. |

---

## 2. Comparison with Incoming BLE Joint Angle Data

By time-aligning the vision model's output (`modelAngle`) directly against the live ground-truth telemetry streamed from the arm sensor (`rawSensor` & `fusedHinge`), we isolated the exact quantitative error profiles across different physical arm movement regimes:

```
                  ┌────────────────────────────────────────┐
                  │ QUANTITATIVE ERROR SUMMARY (VS BLE GT) │
                  └────────────────────────────────────────┘
```

| Angle Regime | BLE Ground Truth | Calibrated Model (`synth_007`) | Raw Model (`synth_009`) |
| :--- | :--- | :--- | :--- |
| **Extension (Straight Arm)** | `RawSensor < 35°`<br>(`Fused > -25°`) | **MAE: 41.5°**<br>Bias: -41.5° (severe over-bend) | **MAE: 32.7°**<br>Bias: -32.7° (severe over-bend) |
| **Mid-Range (Natural Bend)** | `RawSensor: 35°–80°`<br>(`Fused: -25° to -65°`) | **MAE: 24.3°**<br>Bias: -24.3° | **MAE: 14.9°**<br>Bias: -11.6° |
| **Flexion (Acute Bend)** | `RawSensor > 80°`<br>(`Fused < -65°`) | **MAE: 29.1°**<br>Bias: -4.0° | **MAE: 14.4°**<br>Bias: -8.8° |
| **Overall Summary** | Full 0°–125° range | **MAE: 30.2°**, RMSE: 34.4° | **MAE: 21.1°**, RMSE: 25.3° |

---

## 3. Specific Conditions Where Tracking Fails

### Condition 1: Straight Arm / Extension Deadband (< 35° Flexion)
* **What BLE data shows**: When the real arm is fully extended, `rawSensor` reports **8.6° to 13.5°** (model space `fusedHinge = -3° to -8°`).
* **What Vision outputs**:
  * In Log 2 (Calibrated): `modelAngle` outputs **-62.9°** and **-43.7°** (error = **~35° to 60°**).
  * In Log 3 (Raw): `modelAngle` outputs **-33.5°**, **-42.5°**, and **-34.1°** (error = **~28° to 38°**).
* **Failure Mechanism**:
  * The scalar `angle_degrees` head has a severe **positive flexion bias**. Across all 3 logs (thousands of frames), the model **never** outputs an angle flatter than -18° to -25°.
  * At full extension, the arm keypoints (tip, mid, hinge) are maximally separated in the image plane, pushing against the edges of the 192×192 crop. The synthetic dataset lacks sufficient extreme extension examples with diverse crop framing, causing the network to default to a bent prediction.

---

### Condition 2: Deep Flexion (> 90° Acute Bend) & Wrist Occlusion
* **What BLE data shows**: `rawSensor` reaches **100° to 125°** (`fusedHinge = -86° to -101°`).
* **What Vision outputs**:
  * In Log 3: Keypoint detection logs show `tipC = 0.00 (raw=0.000)` across almost all frames where `rawSensor > 95°`.
  * `modelAngle` jumps erratically between **-68.3°** and **-103.9°** (unstable error).
* **Failure Mechanism**:
  * Under acute flexion, the forearm tip (wrist/hand) approaches or occludes the upper arm / camera perspective, collapsing the 2D distance between tip and hinge.
  * When the tip keypoint peak drops to 0, the CNN loses its primary leverage landmark. The scalar head has to guess the angle purely from mid-arm shading, producing high variance.

---

### Condition 3: Full-View Scan Tile Transitions (Crop Discontinuity)
* **What BLE data shows**: Physical arm angle remains constant (e.g. static bend at ~90°).
* **What Vision outputs**:
  * In crop `(320, 0 960x960)` (right side tile): `modelAngle = -37.5°` (matches BLE).
  * In crop `(0, 0 960x960)` (left side tile): `modelAngle = -97.8°` (immediate 60° step jump!).
* **Failure Mechanism**:
  * The direct regression head is **not translation-invariant**. Because it uses global spatial feature pooling without coordinate channels or keypoint anchors, shifting the arm from the center of the crop to the edge completely shifts the feature activations, producing large spurious jumps.

---

### Condition 4: Rapid Dynamic Movements & Latency Phase Lag (~200 ms)
* **What BLE data shows**: BLE sensor updates at ~20 Hz with low latency (< 20 ms), showing smooth transitions (e.g., sweeping from 111.9° down to 12.8°).
* **What Vision outputs**:
  * End-to-end pipeline detection time is logged at `t=176ms–238ms` running at ~4–5 Hz.
  * During the sweep, vision outputs lagged behind the physical arm by 40°–60°.
  * The EKF `_visualPredictionRate` derived from delayed visual frames winds up in the old motion direction, causing overshoot when the user stops or reverses movement.

---

## 4. Problem Deep-Dive

### Problem A: Direct Model Angle Head Bypass & Domain Collapse (Calibrated Dataset ~90° Freeze)
- **Mechanism**:
  - In `HingeAngleEstimator.cs` (lines 322–335), `preferDirectModelAngle = true` causes `EmitDirectModelAngle(det, trust)` to execute whenever the ONNX model has an `angle_degrees` head, immediately returning and bypassing all geometric equations.
  - In all 3 session logs, **100% of frames used `source=ONNX_DIRECT` (`Reproj: 0`)**.
  - The direct angle regression head is a dense MLP (`nn.Linear(64, 1)` + `Tanh` * 180°) trained purely on synthetic renders (`synth_007`). On real Quest 3 passthrough images, the calibrated synthetic model suffers from domain shift: the direct regression head collapses to its prior/mean around **-70° to -85°** (which corresponds to ~80°–95° physical flexion).
  - Even while 2D keypoint `mid` had **0.688 average raw confidence** and was detected in **95.6% of frames**, these keypoint positions were never used to calculate the arm angle.

---

### Problem B: Direct Angle Crop Sensitivity & Full-View Recovery Oscillation (Raw Dataset Jumping Loop)
- **Mechanism**:
  1. **Crop Shifting**: When consecutive detection misses occur, `ForearmKeypointDetector.cs` activates full-view recovery, alternating between square crops `(0, 0 960x960)` and `(320, 0 960x960)`.
  2. **Angle Head Translation Sensitivity**: Because the direct angle head is a global regression network without spatial translation invariance, shifting the crop from `(0,0)` to `(320,0)` alters the perceived bounding box within the crop, causing `modelAngle` to abruptly jump between **-37°** and **-98°** on identical physical poses.
  3. **12-Frame Recovery Hold Timer**: When reacquired, the detector holds that tile for `recoveryCropHoldDetections = 12`. Once the hold expires, it switches crop framing again, triggering the next jump.

---

### Problem C: EKF Outlier Force-Acceptance & Velocity Windup (Slow Return and Cyclic Behavior)
- **Mechanism**:
  1. **Low Rejection Tolerance (`MaxConsecHingeRejects = 1`)**: In `ErrorStateEKF.cs`, an innovation outlier is rejected for only **1 single frame**. On the 2nd consecutive frame, the EKF force-accepts the outlier.
  2. **Predictive Rate Overshoot (`_visualPredictionRate`)**: Once accepted, `ApplyHingeAngleMeasurement` computes `measurementDelta / measurementDt`, ramping `_visualPredictionRate` up to the clamp limit (`±120°/s` or `±180°/s`).
  3. **Exponential Coasting Decay (`HingeCoastSec = 0.4s`, `HingeCoastDecayTau = 0.35s`)**: When the detector pauses or loses confidence during crop reacquisition, the EKF constant-velocity model extrapolates the high velocity forward until `HingeCoastSec` triggers exponential decay, gradually returning `_x[IDX_PHI_DOT]` to 0.
  4. **Slow Kalman Gain Convergence**: When the true angle (-37°) is detected again, the Kalman gain `K = P_phi / (P_phi + R)` slowly pulls the state back. As soon as it nears the correct angle, another crop change occurs, restarting the cycle.

---

### Problem D: Flawed Confidence Metric for Direct Angle Head
- **Mechanism**:
  - In `ForearmKeypointDetector.cs` (lines 1038–1040):
    ```csharp
    float modelAngleConfidence = modelAngleValid
        ? Mathf.Clamp01((rawTip + rawMid + rawHinge) / 3f)
        : 0f;
    ```
  - The direct angle regression head does not output an uncertainty metric.
  - The confidence `angleC` is computed as the average peak response of the three 2D heatmaps.
  - Even when the angle regression head produces a collapsed or erroneous angle (~-90°), if the mid keypoint has high response (e.g. 0.70), `angleC` is computed as `0.30–0.50`, causing `KalmanPoseFusion.cs` to treat the corrupt angle as a high-confidence measurement.

---

### Problem E: Keypoint Generalization vs. Direct Angle Head Generalization
- **Analysis of Log Detections**:
  - **2D Mid Keypoint**:
    - Log 2 (Calibrated): **95.6%** valid detections (`rawMid` avg = `0.688`)
    - Log 3 (Raw): **96.9%** valid detections (`rawMid` avg = `0.513`)
  - **2D Tip Keypoint**:
    - Log 2 (Calibrated): **75.6%** valid detections (`rawTip` avg = `0.490`)
    - Log 3 (Raw): **31.2%** valid detections (`rawTip` avg = `0.185`)
  - **2D Hinge Keypoint**:
    - Log 2 (Calibrated): **35.6%** valid detections (`rawHinge` avg = `0.220`)
    - Log 3 (Raw): **25.0%** valid detections (`rawHinge` avg = `0.131`)
- **Key Finding**:
  - The 2D keypoint detectors (especially `forearm_mid` and `forearm_tip`) transfer remarkably well to real Quest passthrough images.
  - However, the direct scalar `angle_degrees` head suffers from severe domain gap.
  - Because `preferDirectModelAngle = true`, the system threw away the strong 2D keypoint localization data and relied entirely on the broken scalar regression output.

---

### Problem F: Spatial Anchor & Base Pose Tracking Errors
- **Log Evidence**:
  - `SaveAnchorAsync failed for corner 0..3. Status: FailurePermissionInsufficient`
  - `Anchor creation timed out for corner 0..3.`
- **Consequences**:
  - Spatial anchors could not be saved to Horizon OS persistent storage due to permission / runtime issues.
  - In `KalmanPoseFusion.cs`, `_anchorPoseTrusted` remained false or coasted on stale smoothed poses, degrading prior pose estimation for arc-crop bounding box generation.
