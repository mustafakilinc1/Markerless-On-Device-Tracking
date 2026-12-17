### matched
| metric | ft_016 | ft_017 | ft_018 |
|---|---|---|---|
| duration s (sweeps) | 44 (3) | 50 (4) | 41 (4) |
| estimates / accepted | 736 / 646 (88%) | 788 / 612 (78%) | 667 / 561 (84%) |
| rejects | KpMismatch 77, HighSigma 9, NonArcCrop 4 | KpMismatch 132, NonArcCrop 34, HighSigma 8, CropOOD 2 | NonArcCrop 43, KpMismatch 34, CropOOD 22, HighSigma 7 |
| BLE range model_deg | -111..7 | -111..9 | -111..8 |
| emitted (fused) accepted zero-lag MAE/med/p95/bias | 5.7 / 4.9 / 15.0 / -0.5 | 5.3 / 4.1 / 12.9 / -2.2 | 6.1 / 6.2 / 13.9 / -0.3 |
| emitted (fused) accepted best-lag | 5.1 / 4.5 / 13.1 / -0.4 @+180ms | 4.3 / 3.0 / 9.6 / -2.7 @+130ms | 5.4 / 5.1 / 11.7 / -0.3 @+150ms |
| emitted (fused) accepted vs clamped, zero-lag | 5.1 / 3.8 / 15.0 / +0.1 | 4.6 / 2.6 / 12.9 / -1.5 | 4.8 / 3.4 / 13.9 / +0.9 |
| model angle, accepted zero-lag MAE/med/p95/bias | 7.1 / 5.8 / 19.1 / -2.5 | 8.5 / 5.7 / 27.6 / -4.7 | 6.1 / 5.1 / 17.3 / +0.4 |
| model angle, accepted best-lag | 6.4 / 5.4 / 16.3 / -2.4 @+150ms | 8.0 / 5.4 / 24.9 / -5.2 @+120ms | 5.5 / 4.7 / 15.0 / +0.4 @+80ms |
| model angle, accepted vs clamped, zero-lag | 6.6 / 5.2 / 19.1 / -1.9 | 7.8 / 5.0 / 27.6 / -4.0 | 5.1 / 3.1 / 17.0 / +1.6 |
| model angle, all detections zero-lag MAE/med/p95/bias | 9.1 / 6.2 / 28.7 / -3.9 | 18.1 / 7.3 / 89.9 / -14.4 | 21.6 / 6.2 / 127.4 / -16.0 |
| model angle, all detections best-lag | 8.2 / 5.9 / 25.7 / -3.4 @+200ms | 17.7 / 7.5 / 89.9 / -14.7 @+130ms | 21.2 / 5.6 / 127.4 / -16.0 @+80ms |
| model angle, all detections vs clamped, zero-lag | 8.6 / 5.8 / 28.7 / -3.4 | 17.0 / 6.5 / 84.2 / -13.2 | 19.8 / 4.6 / 120.5 / -13.9 |
| accepted_emitted bin > -40 (best-lag) n, MAE, bias | 254, 5.0, +1.8 | 233, 5.1, -3.3 | 268, 5.1, -1.2 |
| accepted_emitted bin -40..-80 (best-lag) n, MAE, bias | 123, 8.5, +1.7 | 104, 7.3, -3.8 | 136, 8.9, +4.4 |
| accepted_emitted bin -80..-130 (best-lag) n, MAE, bias | 269, 3.7, -3.4 | 275, 2.4, -1.8 | 157, 3.0, -2.8 |
| accepted_corrected bin > -40 (best-lag) n, MAE, bias | 252, 5.6, -1.1 | 232, 11.9, -11.1 | 267, 7.6, +1.0 |
| accepted_corrected bin -40..-80 (best-lag) n, MAE, bias | 123, 7.1, -6.8 | 104, 10.3, -9.5 | 137, 3.7, +2.2 |
| accepted_corrected bin -80..-130 (best-lag) n, MAE, bias | 271, 6.8, -1.7 | 276, 3.8, +1.5 | 157, 3.5, -2.2 |
| raw all bin > -40 (zero-lag) n, MAE, bias | 268, 7.4, -2.0 | 309, 30.6, -29.3 | 373, 35.1, -28.7 |
| raw all bin -40..-80 (zero-lag) n, MAE, bias | 168, 12.8, -12.4 | 156, 19.3, -18.5 | 134, 4.7, +2.9 |
| raw all bin -80..-130 (zero-lag) n, MAE, bias | 300, 8.5, -0.9 | 323, 5.6, +1.8 | 160, 4.5, -2.2 |
| jumps>20 emitted: total (not explained by BLE) / pairs | 0 (0) / 638 | 12 (11) / 601 | 6 (6) / 558 |
| jumps>20 model angle accepted | 1 (1) / 638 | 12 (11) / 601 | 1 (1) / 558 |
| capture->result ms med/p95 | 59 / 75 | 65 / 76 | 62 / 77 |
| emit-capture ms med/p95 | 60 / 75 | 65 / 76 | 62 / 77 |
| infer ms med/p95 | 23.6 / 24.2 | 9.3 / 12.1 | 7.3 / 10.1 |
| offset/nudge | [5.89] / [10.0, 10.0] | [5.89] / [10.0, 10.0] | [5.89] / [10.0, 10.0] |