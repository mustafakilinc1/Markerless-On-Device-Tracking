# Headset rig: ft_016 vs ft_017 vs ft_018, all on qinfer (2026-12-11)

Repeat of the 12/07 comparison (`experiment-model-comparison-2026-12-07.md`) now that ft_018 has a
qinfer export (7cdb5ebc). Experiment APK `MRNeuroExperiment_ft018q_20261211_0755.apk`, built
from 7cdb5ebc with the Experiment Headset scene regenerated. The model was picked at launch with
`run_experiment.py --model`. All three backends were `qinfer-fp32-ocbtw-k1`.
Camera path: MRUK (the production app still has no `camdirect.txt`), luma sync.
Playlists: `real_v004_s200`, `synth_v007_s200` (200 items each).

All runs: detection rate 1.00, screen in view, adb/bridge clock methods agree to <= 0.013 ms,
display-to-capture fit ok (6-11 ms). Each run kept 1,129-1,213 detections. Every run carries the
same "capture time cross-check differs by 34-45 ms" flag, as on 12/07.

Noise floor (ft_016 repeated on the real playlist): 3.1° MAE, 0.9° median, 10.7° P90. That is
about twice the 12/07 noise.

## Real frames (v004)

| run | model | MAE | median | P90 | bias | capture→result ms | kept det |
|---|---|---|---|---|---|---|---|
| 20261211_080136_real_ft016q | ft_016 | 27.32 | 21.52 | 59.67 | -14.94 | 16.2 | 1130 |
| 20261211_080846_real_ft016q_rep | ft_016 | 30.47 | 22.45 | 70.35 | -17.13 | 16.2 | 1143 |
| 20261211_080406_real_ft017q | ft_017 | 31.97 | 27.26 | 71.37 | -13.67 | 5.1 | 1202 |
| 20261211_080625_real_ft018q | ft_018 | 32.58 | 25.74 | 72.42 | -20.72 | 4.2 | 1162 |

## Synth frames (v007)

| run | model | MAE | median | P90 | bias | capture→result ms | kept det |
|---|---|---|---|---|---|---|---|
| 20261211_081105_synth_ft016q | ft_016 | 31.85 | 27.41 | 65.02 | +0.06 | 16.5 | 1129 |
| 20261211_081325_synth_ft017q | ft_017 | 30.62 | 25.51 | 66.69 | -1.11 | 5.0 | 1213 |
| 20261211_081542_synth_ft018q | ft_018 | 33.87 | 27.84 | 74.19 | -2.34 | 4.1 | 1162 |

Angles in degrees.

## Conclusions

- **Latency:** on qinfer, ft_018 is the fastest model end to end: 4.1-4.2 ms capture→result,
  vs 5.0-5.1 ms for ft_017 and 16.2-16.5 ms for ft_016. On Sentis on 12/07 it took 27.8 ms.
- **Real frames:**
  - ft_017 and ft_018 are 3-4° MAE worse than the mean of the two ft_016 runs, only just
    beyond today's noise.
  - Their medians are 3-5° higher, well beyond the median noise.
  - ft_018 again has the largest bias (-20.7°).
  - On 12/07 ft_017 matched ft_016, so this needs a repeat.
- **Synth frames:** ft_017 is within noise of ft_016. ft_018 is about 2° MAE worse.
- **Comparison with 12/07:** today every model has higher errors and a much more negative
  real-frame bias (-14 to -21° vs about -4° on 12/07). The headset's view of the screen differs
  from 12/07, so compare models only within one day.
- **Run order:** the runs went in a fixed order (016, 017, 018, 016 repeat), and the ft_016
  repeat was worse than the first run. Part of the gap may be drift over the session. Interleave
  repeats of ft_017 and ft_018 to separate the two.
- The rig films a screen, so these are relative comparisons only. Confirm on the frozen holdout
  and on the real arm before shipping ft_018.

Per-run reports (per-10° bins, plots) are in `ExperimentRuns/<run_id>/analysis/` on the rig
laptop (gitignored).
