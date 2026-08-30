# Real-data splits

`HOLDOUT_SEED = 1337` in `scripts/rkt_config.py` defines the frozen holdout. Training and
fine-tuning must never read that split. When explicit split files are materialized, add
`train.txt`, `val.txt`, and `holdout.txt` here without changing the seed or membership.
