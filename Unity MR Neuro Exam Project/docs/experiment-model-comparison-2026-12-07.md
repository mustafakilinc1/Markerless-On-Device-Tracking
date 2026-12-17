# Headset rig: ft_016 vs ft_017 vs ft_018 (2026-12-07)

Experiment rig (headset unworn, facing the laptop screen), experiment APK
`MRNeuroExperiment_models3_20261207_1116.apk` built from `bdadd727` (runtime model switch).
The model was picked at launch with `run_experiment.py --model` (writes `model_select.txt`).
Camera path: MRUK (the production app had no `camdirect.txt`, so `--camera-mode production`
copied nothing), luma sync. Playlists: `real_v004_s200`, `synth_v007_s200` (200 items each).

All runs: detection rate 1.00, screen in view, adb/bridge clock methods agree to <= 0.01 ms,
display-to-capture fit converged (6-10.5 ms, not at the bound). Every run carries the same
"capture time cross-check differs by 33-45 ms" flag, which affects all models equally.

Noise floor (ft_016 repeated on the real playlist): about ±1.6° MAE and ±1.7° median.

## Real frames (v004)

| run | model | engine | MAE | median | P90 | bias | capture→result ms | kept det |
|---|---|---|---|---|---|---|---|---|
| 20261207_114626_real_ft016 | ft_016 | qinfer | 23.10 | 18.08 | 49.73 | -4.43 | 16.6 | 1128 |
| 20261207_115334_real_ft016_rep | ft_016 | qinfer | 24.69 | 19.74 | 52.47 | -4.39 | 16.8 | 1136 |
| 20261207_114859_real_ft017 | ft_017 | qinfer | 22.65 | 18.75 | 44.80 | -3.11 | 5.1 | 1205 |
| 20261207_115118_real_ft018 | ft_018 | Sentis | 25.85 | 20.32 | 55.25 | -8.92 | 27.8 | 1160 |

## Synth frames (v007)

| run | model | engine | MAE | median | P90 | bias | capture→result ms | kept det |
|---|---|---|---|---|---|---|---|---|
| 20261207_115555_synth_ft016 | ft_016 | qinfer | 29.71 | 22.31 | 69.82 | +4.05 | 16.6 | 1138 |
| 20261207_115816_synth_ft017 | ft_017 | qinfer | 28.71 | 20.35 | 68.13 | +3.82 | 5.0 | 1222 |
| 20261207_120035_synth_ft018 | ft_018 | Sentis | 31.17 | 24.36 | 69.59 | +1.63 | 27.8 | 1152 |

Angles in degrees.

## Conclusions

- **ft_017** is as accurate as the ft_016 teacher, within noise on both playlists. Its lower P90
  on real frames suggests an edge but is not conclusive. It is about 3× faster (5 ms vs 16.6 ms
  capture→result), which also yields more matched detections.
- **ft_018** is 1-2.5° worse in MAE on both playlists, borderline against noise. Its bias on real
  frames doubles (-8.9°). It has no qinfer export, so it runs on Sentis (27.8 ms); its latency
  here says nothing about the model's own cost.
- The rig films a screen, so these are relative comparisons only. Confirm ft_017 on the frozen
  holdout and on the real arm before shipping.

Per-run reports (per-10° bins, plots) are in `ExperimentRuns/<run_id>/analysis/` on the rig
laptop (gitignored).
