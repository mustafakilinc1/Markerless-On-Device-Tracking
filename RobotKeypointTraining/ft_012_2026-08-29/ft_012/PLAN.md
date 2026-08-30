# Plan: ft_012

- Mode: `ft`
- Parent: `runs/synth_012/checkpoints/best_pck.pth`
- Hypothesis: First fine-tune of the v004-raw synthetic lineage (synth_012, angle-loss-trained, synthetic PCK@5=95.35%), combined with real-v003 (rebuild_real_dataset.py correction of real-v002: fy anisotropic-squash fix, un-mirrored labels, recomputed crop_rect under corrected intrinsics) instead of real-v002 used by every prior ft run (ft_002-ft_011, plateaued 46-55% real holdout PCK@5). This intentionally changes two variables at once per explicit request: synthetic lineage (v003-500k-calibrated -> v004-raw) and real dataset (v002 -> v003 label/intrinsics correction). angle_loss_weight=0.3 carried forward from synth_012/ft_011 so the angle head stays supervised on real BLE hinge_angle_degrees during fine-tuning.
- Expected change: Real holdout PCK@5 improves past the 46-55% plateau seen across ft_002-ft_011 by at least 5 points, since v003 fixes label-geometry bugs (anisotropic fy, stale mirror) that could have been capping real-domain accuracy independent of synthetic data quality
- Config changes: `{"angle_loss_weight": 0.3, "data_root": "datasets/synthetic/v004-raw", "real_data_root": "datasets/real/v003"}`
