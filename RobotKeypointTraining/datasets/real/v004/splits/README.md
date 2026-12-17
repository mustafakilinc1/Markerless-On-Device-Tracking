# Real-data splits

`HOLDOUT_SEED = 1337` in `scripts/rkt_config.py` defines the frozen holdout. Training and
fine-tuning must never read that split. When explicit split files are materialized, add
`train.txt`, `val.txt`, and `holdout.txt` here without changing the seed or membership.

v004 is grouped by 10 s capture windows (`RealCropDataset`: "grouped split: 47 windows of
10 s across sessions"): 1,225 train / 290 val / 290 frozen test frames. Nearly all frames
come from one session (`session_20261018_172729`), so the test windows are
same-session, not an unseen-session holdout.
