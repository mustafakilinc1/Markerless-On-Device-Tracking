# Recording poster metrics on the physical arm

`scripts/arm_demo_metrics.py` turns one headset session on the real arm into the numbers
the poster tiles quote. The BLE encoder is the ground truth throughout.

| Tile | What the script measures | Source |
|---|---|---|
| Keypoint accuracy | PCK@5 in 192×192 model-input px, **visible** keypoints, `keypoints_norm` decode vs the encoder-derived label (same as `evaluate.py`; legacy all-keypoint PCK@5 also printed) | capture session, scored offline |
| Angle error | `angle_degrees` head vs label `hinge_angle_degrees` (BLE): MAE, median, p90, within-10°, retained gain, per-20° bins | capture session, scored offline |
| Live angle error | what the headset computed: `raw_model_angle_deg` vs time-aligned BLE | Calibrate Vision CSV |
| Tracking rate / latency | app fps, camera fps, CNN inferences/s, results emitted/s, dispatch→readback ms, camera lag, BLE packets/s | `[TrackingPerf]` and `[BLE] RX` logcat lines |
| Second-eye check (`--secondary`) | the same keypoint/angle metrics on the other passthrough camera, which the model never trains on | `images_right/` + `label.stereo` |

## Quick path

1. Before launching the app: `adb logcat -c`.
2. On the headset, do section 2 below (about 6 minutes).
3. With the headset still plugged in and the app still running:

   ```powershell
   cd D:\data\RobotKeypointTraining
   powershell -ExecutionPolicy Bypass -File scripts\arm_demo_collect.ps1
   ```

   It pulls everything into `arm_demo_<date>_<time>\`, runs `arm_demo_metrics.py`, and
   prints the poster tiles. Re-score a pull later with
   `-OutDir <that folder> -SkipPull`, or try another model with `-Model <path>\model.onnx`.

| Poster tile | Printed as | Definition |
|---|---|---|
| Keypoints within 5 px | `Keypoints within 5 px`, both cameras, frame-weighted | PCK@5 in the 192 px model input, visible keypoints, vs the encoder-derived label |
| Mean angle error | `Mean angle error` | network `angle_degrees` vs encoder, same frames. `live on headset` is the Calibrate Vision number, i.e. what the app itself computed |
| Vision latency | `Vision latency` | dispatch → readback on the Quest, from `[TrackingPerf]` lines. Camera lag (~80 ms) is extra and printed in the full report |
| Manual labels | always 0 | labels come from the encoder and the anchored 3DGS arm |

A new session is fully held out (no model trained on it), which is why the script scores
it with `--split all`. Old sessions that went into fine-tuning are not: score those with
`--split test`.

## Details

"Held-out" means `--split test`: the frozen grouped holdout `fine_tune.py` carves
(`HOLDOUT_SEED` 1337, 10 s session windows, 15%). A brand-new session that no model has
trained on is fully held out, so use `--split all` for it.

## 1. Before the session

* Build and install the APK from **MR Trainer 3DGS Virtual Patient** (package
  `com.unity.anon.mrneuroarm.vpatient`). It is the scene with `captureStereoPairs` on; the
  plain `MR Trainer 3DGS` scene records no second-eye frames.
* Confirm the model the build carries: after launch,
  `adb logcat -d | findstr "Model inputs"` must show
  `outputs=[heatmaps, angle_degrees, keypoints_norm, presence, angle_sigma_degrees] view=True`.
* Clear old logs so the dump contains this session only: `adb logcat -c`.

## 2. On the headset (about 6 minutes)

1. Place the four anchor corners on the robot base, then **Confirm Alignment**. Labels are
   only valid while alignment is confirmed; the ingest drops unaligned frames.
2. Press **BLE Tracking** and wait for the encoder to stream (the hinge follows the arm).
3. Press **Vision Tracking**.
4. Turn **Capture** on. Every Capture off→on starts a new `session_*` folder.
5. Record about **4 minutes**:
   * **Holds:** stop at roughly 0°, −30°, −60°, −90° and −110° for 3 s each. Static frames
     survive the motion filter, and the second-eye check depends on them.
   * **Slow sweeps:** three full sweeps of about 10 s each.
   * Move your head between holds: 0.5–1.0 m from the arm, from both sides and from above.
     Keep your hands off the forearm where you can (hand-occluded keypoints are not scored).
6. Turn **Capture** off.
7. Press **Calibrate Vision (90s + 30s)** and keep sweeping slowly through the full range
   for the whole run. The CSV is written whether or not the fit is accepted.
8. Leave the app running until you have pulled the log.

## 3. Pull the data (PowerShell)

Use PowerShell, not Git Bash: Git Bash rewrites `/sdcard/...` paths. If `adb` hangs, or
the Unity Editor freezes on its splash screen, the adb server is wedged. Run
`taskkill /F /IM adb.exe` and retry.

```powershell
$pkg = "com.unity.anon.mrneuroarm.vpatient"
$out = "D:\data\RobotKeypointTraining\arm_demo_$(Get-Date -Format yyyy-MM-dd_HHmm)"
New-Item -ItemType Directory -Force $out | Out-Null
adb pull "/sdcard/Android/data/$pkg/files/real_captures_full" "$out"
adb pull "/sdcard/Android/data/$pkg/files/calibration" "$out"
adb logcat -d -v time > "$out\headset.log"
```

## 4. Score

```powershell
$py = "C:\Users\anonuser\AppData\Local\Python\bin\python.exe"
cd D:\data\RobotKeypointTraining
& $py scripts\arm_demo_metrics.py --model ft_014_epoch3_onnx\model.onnx `
    --captures "$out\real_captures_full" --split all --secondary `
    --log "$out\headset.log" --cal-csv "$out\calibration\vision_cal_*.csv" `
    --out "$out\metrics.json"
```

* `--captures` runs `ingest_real_sessions.py` with training-identical filters (alignment,
  fresh BLE, FK parity, motion blur, near-duplicates) into `<out>/arm_demo_work/ingested`.
  Delete that folder to re-ingest.
* `--raw <session dir>` scores every labelled frame without filters. It is noisier, but
  matches what the headset saw.
* `--secondary` writes `arm_demo_work/secondary/<session>/qa/*.jpg`. **Look at them before
  quoting any second-eye number**: every circle must sit on the arm.
* Compare models by running the same command with another `--model`.

## How the second-eye frames are handled

* **The folder name is not the eye.** `label.stereo.camera` names the secondary lens. On
  the 10/18 sessions it is `Left`, 6.4 cm to the left of the primary, so `images_right/`
  holds LEFT-eye frames and the model trains on the right eye.
* **Timing.** `stereo.camera_to_world_m` is the primary pose × the rigid
  `primary_to_secondary` transform, so it is a pose at the PRIMARY's exposure time. The
  secondary image is exposed at `t + timestamp_offset_ms` (median −55 ms; outliers of tens
  of seconds). The script re-derives each label at that time: it interpolates the hinge
  angle and the head pose between neighbouring 10 Hz labels, then applies the rigid
  transform. It drops frames with |offset| > 150 ms (`--max-offset-ms`).
* **Subsets.** `static` keeps frames where that compensation moved the label by ≤ 1° of
  hinge and ≤ 0.5° of head rotation. `test_windows` keeps frames inside the primary
  dataset's frozen test windows, i.e. moments the model never trained on from either eye.
* **Crop.** The secondary crop comes from `compute_arc_crop`, the Python port of the
  runtime crop. The build report states how often it reproduces the primary's recorded
  `crop_rect` exactly (2755/2755 on 10/18).
* **Bias check.** A label problem shows up as a systematic offset, not as scatter. A
  session where the model's mean signed error is several px in one direction on every
  keypoint (seen on the short 10/18 session `172633`) has a label/alignment problem.
  Do not quote that session.

## Caveats

* Editor numbers are not Quest numbers. Take rates and latency only from a headset log.
* The poster's old "72 Hz" is the EKF/display output rate, not a measurement. The vision
  pipeline itself ran at about 7 inferences/s on 10/18.
* The old "0.96°" is `HingeGeometrySelfTest`, a simulated test of the reprojection solver
  that ignores the model. The runtime bypasses that solver whenever the network's direct
  angle head is present.
