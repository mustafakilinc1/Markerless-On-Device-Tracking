# Plan: synth_012

- Mode: `synth`
- Parent: `none`
- Hypothesis: Clean re-execution of synth_011 (identical config: v004-raw, angle_loss_weight=0.3) after synth_011's job TIMEOUT'd mid-epoch-8 due to a chunk-sizing bug (internal budget didn't account for ~46min staging/setup overhead before train.py's own clock starts). No scientific variable changes from synth_011 — this run exists only to get a real trained/evaluated result at this dataset scale.
- Expected change: Same as synth_011: synthetic val PCK@5 >= 0.85 gate; val_angle_mae_deg converging toward synth_007/009's ~4.2deg range.
- Config changes: `{"angle_loss_weight": 0.3, "data_root": "datasets/synthetic/v004-raw"}`
