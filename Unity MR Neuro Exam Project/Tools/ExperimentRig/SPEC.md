# Headset-in-front-of-screen experiment rig: contract

The Quest 3 sits (not worn) facing the laptop screen. The PC shows arm images with a
known ground truth; the headset runs the production tracking stack; both sides log with
timestamps on clocks whose offset we measure. Matching a detection to the image that was
on screen when its camera frame was exposed gives per-frame error with no human in the
loop. Every component below implements this contract; change it here first.

## 1. Pieces and where they live

| Piece | Path | Runs on |
|---|---|---|
| PC tools (clock sync, real-frame player, orchestrator, analysis, ledger) | `Tools/ExperimentRig/` (Python 3.14, `C:\Users\anonuser\AppData\Local\Python\bin\python.exe`; `python` on PATH is a broken Store stub) | PC |
| Headset experiment runtime (bridge, luma probe, frame snapshots, HUD) | `Assets/Scripts/Experiment/` | Quest APK |
| Sim arm display (3DGS arm, label overlay, display log) | `Assets/Scripts/Experiment/` (`ExperimentArmDisplay*.cs`) | PC, Editor Play mode |
| Editor tools (scene builders, experiment APK build) | `Assets/Scripts/Experiment/Editor/` | Editor / batch |
| Scenes | `Assets/Scenes/Experiment/Experiment Headset.unity` (APK), `Assets/Scenes/Experiment/Experiment Arm Display.unity` (PC) | |
| Run outputs | `ExperimentRuns/<run_id>/` (gitignored), ledger `ExperimentRuns/ledger.csv` | PC |

## 2. Clocks

- **PC time** `pc_utc_ns`: Python `time.time_ns()` (precise on Windows / Py3.13+). Unity on
  the PC uses `ExperimentClock.UtcNs` (UTC anchor taken once at an edge of
  `DateTime.UtcNow`, then advanced by `Stopwatch`), never raw `DateTime.UtcNow` per frame.
- **Headset time** `dev_utc_ns`: device `CLOCK_REALTIME` (`DateTime.UtcNow` in the app,
  `$EPOCHREALTIME` in `adb shell`). Session logs mostly use `realtime_s` =
  `Time.realtimeSinceStartupAsDouble`; `camera_frames.csv` also has `capture_utc` (ISO).
- **Offset** `offset_ns = dev_utc_ns − pc_utc_ns`, measured NTP-style: request at `t0`,
  device time `d`, reply at `t1`, `offset = d − (t0+t1)/2`, keep the 10% lowest-RTT
  samples, report their median and spread. Two methods, both run pre and post every run:
  1. `adb shell` persistent process, `echo $EPOCHREALTIME` (measured 12/3: RTT 0.5 ms,
     spread 0.03 ms, offset +2439 ms).
  2. Bridge `ping` (below) which also returns `dev_realtime_s`, giving the
     `realtime_s → dev_utc` map for the running app.
  Pre/post offsets are linearly interpolated over the run (drift). The two methods must
  agree within 2 ms or the run is flagged.
- **Optical check** (luma when it has a real swing; else the per-detection signal = max keypoint confidence, 0 when not emitted, fitted to the blink schedule at detection capture times; `display_to_capture.sync_method` says which): full-screen black/white sync bursts (§5) seen by the headset luma
  probe give `display_to_capture_ms` = when the camera actually sees a flip relative to the
  PC's logged flip time (display latency + camera timestamp bias). Analysis subtracts it.

## 3. Headset bridge (`ExperimentBridge`, in the APK only)

TCP on device port **47811**, reached with `adb forward tcp:47811 tcp:47811`.
Newline-delimited JSON. Request `{"id":7,"cmd":"status", ...args}`; reply
`{"id":7,"ok":true, ...}` or `{"id":7,"ok":false,"error":"..."}`. One client at a time is
enough; survive client disconnects; never block the Unity main thread on the socket.

| cmd | args | reply fields | notes |
|---|---|---|---|
| `ping` | – | `dev_utc_ns`, `dev_realtime_s`, `app_frame` | Answered **on the socket thread** right after reading the line. `dev_realtime_s` comes from a Stopwatch→realtime map the main thread refreshes every frame. |
| `status` | – | `session_id`, `session_dir` (absolute device path), `scene`, `app_id`, `build_guid`, `condition`, `tracked_crop`, `backend`, `camera_streaming`, `fps`, `detections` (count), `last_detection` {`realtime_s`,`angle_deg`,`angle_conf`,`tip_conf`,`mid_conf`,`hinge_conf`}, `luma`, `dump_every_n` | |
| `mark` | `label` | `dev_utc_ns`, `dev_realtime_s` | `HeadsetSessionLog.RecordEvent("experiment_mark", label)` |
| `set_condition` | `index` or `label` | `condition` | via `TrackingSessionConditions.Apply` |
| `set_tracked_crop` | `on` | `condition` | |
| `get` / `set` | `target` (`TypeName.member`), `value` (JSON scalar) | `value` | Reflection on every active instance of a component type in the scene; public or `[SerializeField]` fields/properties of bool/int/float/double/string/enum. Lets the loop sweep parameters without an APK rebuild. Log every `set` as an event. |
| `luma` | `on` | `luma` | Enables `ExperimentLuminanceProbe` |
| `snapshot` | `max_width` (default 640) | `path` (device), `capture_utc`, `realtime_s`, `source` | Saves a camera frame under `<session_dir>/experiment_snapshots/`; reply when written. Upright. Normal camera path: next `OnNewFrame`, JPEG. Direct camera mode 3 (no `OnNewFrame`): writes `camdump.txt`, waits for the detector's full-frame `camdump/direct_*.png`, copies it (PNG, full resolution, `max_width` ignored, capture time approximate ~1 s). |
| `vision` | `on` (optional) | `vision` | `KalmanPoseFusion.SetVisionTracking(on)`; no `on` = query. `status` also carries `vision`. |
| `dump` | `every_n` (0 = off), `max_width` | `dump_every_n` | Same as snapshot, periodically, to `<session_dir>/experiment_frames/` with `frames.csv` (file, realtime_s, capture_utc). |
| `flush` | – | – | Forces the session writer to flush to disk |
| `commands` | – | `commands` | |
| `quit` | – | – | `Application.Quit()` |

The bridge also writes `experiment_sync.csv` (`dev_utc_ns,dev_realtime_s`) once per
second into the session log, so the realtime→UTC map exists even if the PC never pings.

## 4. Headset session logs (already exist; do not break)

`HeadsetSessionLog` writes `files/headset_sessions/<session_id>/` per app launch:
`detections.csv` (one row per detection; `emit_realtime_s`, `capture_to_result_ms`,
`angle_deg`, keypoints in full-frame px, confs, `crop_*`, `condition`, …),
`camera_frames.csv` (`capture_utc`, `receive_realtime_s`, …), `detector_perf.csv`,
`estimator.csv`, `events.csv`, `manifest.json`. Experiment additions in the same dir:
`experiment_sync.csv`, `experiment_luma.csv`
(`capture_utc,receive_realtime_s,capture_lag_ms,luma_mean,luma_center`), snapshots, dumps.

Camera capture time of a detection: `capture_realtime_s = emit_realtime_s −
capture_to_result_ms/1000` (works in every camera mode), cross-checked against
`camera_frames.csv` by joining `capture_notice_realtime_s` = `receive_realtime_s` when
that table has rows.

## 5. What the PC shows (both displays)

Screen layout, `W×H` = the laptop's native resolution, fullscreen, black background:
- **Image rect**: the arm image letterboxed into the area between a top band and a bottom
  band, each `0.08·H` tall, horizontally centred. Its rect is logged.
- **Content box** = the image rect widened by `1.08·0.12·H` on each side (clamped to the
  screen). Markers, code and label are placed relative to it, not to the screen edges
  (12/3: on the 3440×1440 ultrawide, screen-corner markers forced the headset so far back
  that the arm became small in the camera image). Reference: `rig/layout.py`; the Unity
  port `ExperimentDisplayLayout.cs` must stay identical.
- **Bottom band** (label, between the bottom markers): white text, large enough for a
  human to read in a headset snapshot: `#<seq>  <item_id>  GT <angle>°  <source>  shown <hh:mm:ss.mmm>`.
- **Top band**: a **16-bit binary code** of `seq` (white/black cells with a black-white
  start guard) centred between the top markers, for decoding from headset frames.
- **ArUco markers** `DICT_4X4_50` ids 0,1,2,3 at the top-left, top-right, bottom-right,
  bottom-left corners of the content box, side `0.12·H`, with a white quiet zone, never on
  the image. `aim.py` uses them to confirm the headset frames the whole content box.
- **Sync burst**: the whole screen alternates black/white (`sync.style` `flash`, default; for luma) or a fixed ARM image/black (`style` `arm`; for the detection-signal sync) over a seeded random sequence
  (default 24 segments, 120–400 ms each, seed in the playlist), at run start and end.

`display_log.csv` (one row per change of what is on screen):
`seq,item_id,source,event,pc_utc_ns,hold_ms,gt_angle_deg,gt_tip_x,gt_tip_y,gt_mid_x,gt_mid_y,gt_hinge_x,gt_hinge_y,img_x,img_y,img_w,img_h,screen_w,screen_h,src_path,level`
- `event` ∈ `start`, `show`, `blink`, `end`. `level` (0/1) only for `blink`.
- `pc_utc_ns` is taken right after the presenting call returns (vsync on).
- GT keypoints are **screen pixels, top-left origin** (real: label px mapped through the
  image rect; sim: projected keypoints). Empty when unknown.
- Continuous sim motion logs one `show` row per presented frame (same `item_id`).

## 6. Playlist JSON (input to both displays)

```json
{
  "name": "v003_holdout_angles",
  "sync": {"start": true, "end": true, "segments": 24, "seed": 7, "min_ms": 120, "max_ms": 400},
  "default_hold_ms": 500,
  "items": [
    {"id": "real_00042", "source": "real", "image": "D:/.../images/real_00042.jpg",
     "label": "D:/.../labels/real_00042.json", "hold_ms": 500},
    {"id": "sim_a-60_v0", "source": "sim", "hinge_deg": -60, "view": "front", "hold_ms": 500},
    {"id": "sweep_0", "source": "sim_sweep", "from_deg": -10, "to_deg": -130, "deg_per_s": 30, "view": "front"}
  ]
}
```
Python player plays `real` items (GT from the label JSON: `hinge_angle_degrees`,
`keypoints[]` in `image_width×image_height` px). The Unity display plays `sim` and
`sim_sweep` items. Both play sync bursts. Angles use the label/model convention
(`hinge_angle_degrees`, range about [−140, 0]).

## 7. Run directory

`ExperimentRuns/<yyyyMMdd_HHmmss>_<name>/`:
`run.json` (args, playlist copy, git commit + dirty flag, apk path + sha256, device
serial, app id, condition, `set` overrides), `clock_sync_pre.json`,
`clock_sync_post.json`, `display_log.csv`, `preflight.jpg`, `headset/` (the pulled
session dir), `analysis/` (`metrics.json`, `report.md`, `matched.csv`, plots). One
ledger row per run in `ExperimentRuns/ledger.csv`.

## 8. Matching and metrics (analysis)

1. Detection capture time → device UTC (bridge sync map, else `camera_frames.csv`) →
   PC time (interpolated offset) → minus `display_to_capture_ms` → displayed `seq`.
2. Discard detections within `guard_ms` (default 60) of a display change and during sync
   bursts. Mark `settled` when ≥ `settle_ms` (default 250) after the change.
3. Metrics, overall and per 10° GT bin: items shown, items with ≥1 emitted detection,
   detection rate, angle error (signed bias, MAE, median, P90), angle-available rate,
   keypoint confidences, `capture_to_result_ms` and detector compute ms (median/P90),
   sync quality (offset spread, method disagreement, drift, `display_to_capture_ms` and its
   fit residual), luma swing (screen-in-view check). Keypoint pixel error only when headset
   frames + ArUco homography exist (optional).
4. `--baseline <run_id>` adds deltas. Ledger row: run_id, git commit, apk sha, condition,
   overrides, playlist, n_items, detection rate, MAE, median, P90, bias, latency medians,
   display_to_capture_ms, notes.

## 9. Device prep (orchestrator)

Wake (`input keyevent KEYCODE_WAKEUP`), keep awake unworn
(`am broadcast -a com.oculus.vrpowermanager.prox_close`; restore with
`automation_disable` at the end), install the experiment APK if asked, `pm grant` its
runtime permissions, `am start -S -n <app_id>/com.unity3d.player.UnityPlayerGameActivity`,
`adb forward`, wait for `status`. Experiment app id:
**`com.unity.anon.mrneuroarm.experiment`** (coexists with `.vpatient`).
