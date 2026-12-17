# Quest 3 camera sensor→app latency (2026-12-11)

These experiments measure how long a passthrough camera frame takes from its sensor timestamp until the
app has it, and what changes that time.

Setup:
- Experiment APK on the headset (unworn), showing a real frame on the laptop screen.
- ft_018 on qinfer.
- Measurement: `Tools/ExperimentRig/lagprobe.py`, a 1-minute probe. It launches the app with a
  camera config and summarizes the app's own 5 s logcat windows: `[CamDirect]` for Camera2,
  `[CamLag]` for MRUK, `[TrackingPerf]` for sensor→result.
- Results are recorded in `ExperimentRuns/_lagprobe/ledger.csv` (gitignored).
- Run-to-run noise is about ±0.5 ms.

## Results

| path | sensor→app avg | min | sensor→result avg |
|---|---|---|---|
| Camera2 probe, no processing (camdirect mode 2) — the floor | 24.5 ms | 21–22 ms | – |
| MRUK `PassthroughCameraAccess` (production) | 33–36 ms | 21 ms | ~37 ms |
| Direct mode 3, default (dummy SurfaceTexture output) | 35–36 ms | 21 ms | 50–55 ms |
| Direct mode 3, `dummy=0` | ~31 ms (9 runs, 30.7–31.7) | 21 ms | ~36 ms |

- **Sensor timing.** Timestamps are phase-locked to the 72 Hz display grid. Exposure stays at
  6 ms; the HAL ignores `exp=` and `fps=90`.
- **MRUK lag.** MRUK frames reach the app quantized in 13.9 ms steps (22/35/49 ms), usually one
  display frame late. This also happens with tracking off, so MRUK adds the delay. The extra polls
  (`camlag_mode`) never catch a frame earlier, and `camfps=60` is slightly worse.
- **Direct mode 3 lag.** In mode 3, late frames arrive in dense sensor sequences. Each is one
  camera frame behind, and the camera rate drops from 59 to about 37–46 fps. The camera stack's
  per-frame throughput falls under intermittent inference plus rendering:
  - Removing the dummy output stream recovers 4–5 ms.
  - Unlimited detections reach the floor, but the app falls to 14 fps.
- **No gain beyond noise:** ImageReader `maxImages` 6, copy-and-close before inference, 1/2/4
  native threads, spin on, `blockpend=0`, fixed config A, CPU/GPU Boost, 640x480 stream, 30 fps
  sensor.
- **About 2 ms (one run):** eye resolution 0.7 + high foveation.

## Knobs added

- `files/camdirect_java.txt` (read by `CamDirectProbe.java` at start):
  - `imgs=N` — ImageReader maxImages
  - `copy=1` — copy the YUV planes and close the Image before inference
  - `dummy=0` — no dummy SurfaceTexture output
  - `frames=1` — per-frame `camdirect_frames.csv`
- `camdirect.txt` token `blockpend=0` — without `cycle=`, block the main thread only while RUNNING.
- The `[CamDirect]` log line now ends with a 2 ms arrival-lag histogram (`lagHist2ms`).

## Direct path, round 2 (no MRUK)

All runs below use `dummy=0`, interleaved with baselines (33.3 / 33.25 ms):

| variant | avg lag | sensor→result |
|---|---|---|
| `isp=off` | 33.45 | 38–40 |
| `isp=fast` | 33.2 | 38–40 |
| `tpl=record` | 33.65 | ~39 |
| `tpl=zsl` | no frames delivered | – |
| `prio=-8` | 33.65 | ~39 |
| `nores=1` | 33.9 | ~39 |

None of these beats the baseline. The capture request itself is not the bottleneck.

The baseline rose from about 31 ms to 33.3 ms (min 20.9 → 22.9) because auto-exposure went from
6.0 ms / ISO 775 to 10.1 ms / ISO 1600: the scene got darker. Lag grows by about half of any extra
exposure. Compare only runs with equal exposure. The `[CamDirect]` line logs `exp avg/min/max`.
