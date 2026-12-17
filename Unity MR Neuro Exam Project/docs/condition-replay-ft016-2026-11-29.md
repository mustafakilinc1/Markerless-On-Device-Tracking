# Offline A/B of the session tracking conditions with ft_016 · November 29, 2026

The fused angle is the only session condition that clearly improves hinge accuracy. On the 159 real frames that ft_016 never trained on, B+arc+fused cut the filtered hinge error from 5.46° to 2.91° against condition A (95% CI of the change −5.5° to −0.9°). It also roughly halved the mid-flexion under-read. The recovery policy (A vs B) and arc-only angles made no difference that could be acted on. The tracked crop hurt until a fallback bug in the detector was fixed. With the fix, it neither helps nor hurts on this data.

## What was run

`ConditionReplayBatch` (Editor, batch mode) replays real captured frames through the shipped runtime pieces: `ArcCropSolver`, `TrackedCropPolicy`, the preprocess shader, the Sentis worker with the `view` input, `DetectionBuilder`, a real `HingeAngleEstimator` and a real `ErrorStateEKF`. The clock is built from the capture timestamps. It adds three things to `GeometryReplaySelfTest`:

- **The detector's crop state machine:** full-view scan after N misses, the `retryArc` alternation, the recovery-crop hold, the tracked-crop lock and refresh, and the last-valid-crop fallback. Without it, conditions A and B would be identical.
- **The `presence` and `angle_sigma_degrees` outputs,** set on each detection the way the detector sets them. The fused angle depends on sigma.
- **Closed-loop priors:** the tracked-crop window is centred on the replay EKF's hinge state, as `KalmanPoseFusion` does on device. Base position and rotation come from each frame's label.

Conditions are read from `TrackingSessionConditions.Conditions` and applied through the same settings the in-headset switch changes. The detector, estimator and filter settings come from `MR Trainer 3DGS Virtual Patient.unity`, which is opened read-only. The tracked-crop settings are the component defaults, because the scene doesn't store them.

- **Model:** `Assets/Training/ft_016_epoch1/model.onnx` (ONNX SHA-256 prefix `08fd5c106023dfbe`).
- **Real data:** `v004_full_sample1000` from RobotKeypointTraining, 1,000 random frames of v004's 1,805 from two Quest 3 sessions on 2026-10-18. The physical range gate, [−110.3°, 0°], comes from the session manifest.

## Most of the sample was training data

ft_016 was fine-tuned on 1,515 real samples. That is exactly v004's train (1,225) and validation (290) splits. Only the frozen holdout (`HOLDOUT_SEED = 1337`, 10 s capture windows) is clean. I rebuilt that split for the sample. All 47 windows are present, so the shuffle is exact, and the estimated holdout size of 287 frames matches the documented 290.

That leaves **159 holdout frames in 7 windows** and **841 seen frames**. The raw angle-head error is 5.73° on the holdout and 2.89° on the seen frames, so the holdout is the result to rely on. The holdout windows come from the same session as the training data. They are not a new session.

Confidence intervals resample whole 10 s windows, with 4,000 resamples. With seven holdout windows, the holdout intervals are wide.

## Results after the tracked-crop fix

"Filtered error" is the absolute error of the EKF hinge output against BLE ground truth. "Δ vs A" is the paired change in that error.

**Holdout (159 frames)**

| Condition | Angles emitted | Filtered error, mean | p90 | Bias | Error at −60…−90° (n=18) | Error below −90° (n=36) | Δ vs A [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 99% | 5.46° | 13.5° | +0.42° | 9.8° | 3.7° | — |
| B, B+arc | 99% | 5.06° | 13.1° | +0.14° | 8.0° | 3.8° | −0.41 [−1.3, 0.0] |
| **B+arc+fused** | 100% | **2.91°** | **6.8°** | +0.66° | **4.7°** | **1.2°** | **−2.55 [−5.5, −0.9]** |
| A+tc | 97% | 4.62° | 12.3° | −0.58° | 9.0° | 2.7° | −0.84 [−3.2, +0.5] |
| B+tc, B+arc+tc | 96% | 4.82° | 12.4° | −1.80° | 10.4° | 2.6° | −0.64 [−2.6, +0.5] |
| B+arc+fused+tc | 100% | 2.72° | 5.5° | +0.46° | 4.7° | 1.3° | −2.74 [−5.9, −0.9] |

**Seen (841 frames)**

| Condition | Angles emitted | Filtered error, mean | p90 | Δ vs A [95% CI] |
| --- | ---: | ---: | ---: | ---: |
| A | 98% | 2.84° | 5.8° | — |
| B, B+arc | 99% | 2.64° | 5.8° | −0.19 [−0.7, +0.1] |
| B+arc+fused | 100% | 1.46° | 2.9° | −1.37 [−1.9, −0.9] |
| A+tc | 99% | 2.80° | 5.8° | −0.03 [−0.4, +0.3] |
| B+tc, B+arc+tc | 99% | 2.71° | 5.7° | −0.12 [−0.6, +0.3] |
| B+arc+fused+tc | 100% | 1.52° | 3.0° | −1.32 [−1.8, −0.9] |

- **Fused angle.** Fused is the only change whose interval excludes zero on both strata.
- **A vs B.** Condition A's full-view scans (7) and recovery crops (17) produced its worst misreads, for example ground truth −2.6° read as −51°. Under B, three consecutive misses never happened, so every crop was an arc crop. That is also why B+arc equals B: arc-only angles never had a recovery or full-view angle to reject. On device, where misses come in runs, the two can differ.
- **Tracked crop, compared with the same condition without it:**

  | | Holdout | Seen |
  | --- | ---: | ---: |
  | A+tc vs A | −0.84 [−3.2, +0.5] | −0.03 [−0.4, +0.3] |
  | B+tc vs B | −0.24 [−1.3, +0.5] | +0.07 [−0.2, +0.3] |
  | fused+tc vs fused | −0.19 [−0.45, +0.03] | +0.05 [−0.1, +0.2] |

  None of these is distinguishable from zero.

## Tracked-crop fallback bug (fixed)

**The bug.** While the tracked crop was locked, a narrow hinge window whose projection fell off-screen sent `ComputeArcCrop` to `GetFallbackCrop`. That reuses the last crop rectangle and marks the frame out of distribution, so the estimator rejected the angle as `CropOutOfDistribution`. The detections themselves were nearly always strong, which kept the lock. The loop broke only at the 2 s full-sweep refresh.

**Before the fix**, with tracked crop on:
- 55 of 1,000 frames went this way, in 20 runs of up to 1.4 s.
- Half of them had ground truth above −10° (arm near full extension).
- Some happened when the window had widened to the full −140…0° range. The tighter tracked padding (1.5 vs 2.0) alone moved the box off-screen near the frame edge.
- Angles emitted dropped to 92–93%, and tracked crop made every condition worse on the seen frames, by +0.5° [+0.1, +1.3] in the fused case.

**The fix.** `TrackedCropPolicy.Solve` tries the narrow window and, if it fails, solves the full sweep in the same frame. The detector and the replay both call it, so the two cannot drift apart. The crop source is logged as `Arc(tracked-failed)` and counts as a full-sweep crop for the refresh timer. `TrackedCropSelfTest` now covers the fallback, the unchanged success case and the unlocked case.

**After the fix:** zero fallback frames and 63 `Arc(tracked-failed)` crops. Tracked-crop-off runs are byte-identical to before the fix.

## Cross-checks

- **Geometry.** Forward kinematics from the stored geometry reproduces every label pixel, and the replayed arc crop equals the recorded `crop_rect` on 1,000 of 1,000 frames.
- **State machine off.** Condition A with the state machine disabled gives a raw-angle error of 3.241°. `GeometryReplaySelfTest` gives 3.240° on the same frames.
- **Independent Python scoring** (onnxruntime, the training repo's `RealCropDataset` preprocessing, recorded crops). Overall error is 3.34° vs Unity's 3.24°. The per-frame median difference is 0.36° (p95 2.0°). The training pipeline resizes bilinearly; Unity samples a mip chain.
- **Unstable frames.** A few frames in the 172729 session (stems 2782–2898) flip by up to 66° between the two pipelines, for example 02857: Unity −19°, Python −85°, ground truth −24°. ft_016 is unstable on that stretch, and the worst Python errors cluster there.
- **Sigma calibration.** On the real sample, |error| < σ on 84% of frames and < 2σ on 97% (median σ 5.0°), so σ is conservative on real data. On synthetic v007 it is close to nominal (68% / 94%).

## Synthetic v007 (no camera geometry, so no conditions)

On 1,000 random v007 crops, ft_016's raw angle-head error is 9.1° (median 5.3°, p90 19.6°). It under-reads at low flexion (bias −5.1° in 0…−30°) and over-reads past −90° (+7.5°).

## Limits

- **Frame spacing.** The sample takes random frames, not consecutive ones. The median gap between frames is 0.27 s, the p90 gap is 1.0 s and the longest is 6.5 s; the device detects at about 10 Hz. Longer gaps weaken EKF prediction and the tracked-crop rate estimate, and change how often the 2 s refresh fires relative to detections. A consecutive capture would test the recovery policy and tracked crop more fairly.
- **Vision-only filter.** The replay EKF uses vision alone, with no BLE input and no adaptive measurement noise. Measurements are applied at capture time, without latency.
- **Not ported from the detector:** the rate cap and the readback-failure miss paths. Logging is also left out.

## Reproducing

```
Unity.exe -batchmode -projectPath <project> -executeMethod ConditionReplayBatch.RunHeadless
          [-crbData rkt_samples/v004_full_sample1000] [-crbModel Assets/Training/ft_016_epoch1/model.onnx]
          [-crbOut Logs/ConditionReplay] [-crbConditions A,B,B+arc,B+arc+fused,A+tc,...]
```

Leave out `-nographics`: Sentis `GPUCompute` and the preprocess blit need a GPU device. Each run writes per-frame `frames_<condition>.csv` files and `summary.md` / `summary.json`. The batch call takes about four minutes for all ten runs. The seen/holdout split and the window bootstrap were computed from the per-frame CSVs. They are not part of the harness.
