# Plan: ft_018

- Mode: `ft`
- Parent: `exports/ft_016_epoch1/fine_tuned.pth`
- Hypothesis: A 0.276-GMAC student (s025 widths, same contract/op families/48x48 heatmaps) distilled from the frozen ft_016_epoch1 teacher along the teacher's own synth->runtime-crop-ft recipe keeps the information Unity's fused estimator uses: real-val keypoint PCK@5, angle MAE (recorded + full crop), presence and heatmap peaks close to the teacher's at a fraction of its 1.962 GMAC.
- Expected change: Real-val (v004_full dev) angle MAE within ~1 deg and PCK@5 within ~3 pt of ft_016_epoch1 (s050 closer than s025); peaks and sigma coverage close to the teacher's; fused replay (Unity) decides release.
- Config changes: `{"data_root": "datasets/synthetic/v007", "real_data_root": "datasets/real/v004_full", "student_widths": "s025"}`
