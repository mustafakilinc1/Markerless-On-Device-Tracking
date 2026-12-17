# Robot Keypoint Detector — training workspace

This repository trains the markerless keypoint heatmap network used by the MR Neuro Exam
Task Trainer. It supports legacy hand-runs and reproducible train → evaluate → improve loops
on the institutional HPC cluster.

## What is included in this artifact

- Code, configs and cluster templates for the synthetic training, real fine-tune and student distillation stages.
- Run records (config, metrics, gate results, plans) for the deployed teacher `runs/ft_016` and the students `runs/ft_017` and `runs/ft_018`, and their ONNX exports with provenance manifests in `exports/`.
- The headless Python/gsplat dataset generator in `generator/`. No deployed model was trained on its output.
- Not included: dataset images and labels, PyTorch checkpoints, per-run code snapshots and job scripts, and the run record of `synth_018`, the synthetic parent of `ft_016`.

## Repository contract

```text
datasets/                    Versioned data, shared by every iteration
  synthetic/v001/
  real/v001/
configs/                     Shared base configs and the frozen evaluation gate
cluster/                     HPC Slurm templates and node-local staging helper
scripts/                     Canonical source code and workflow utilities
runs/
  EVALUATIONS.md             Generated master comparison
  jobs.tsv                   Slurm job-to-run mapping
  baseline_000/              Pre-loop checkpoint record
  synth_001/                 One immutable synthetic iteration
  ft_001/                    One immutable real fine-tune iteration
releases/                    Models promoted only after a holdout PASS
checkpoints/                 Legacy outputs retained for backward compatibility
```

Dataset images, labels, backgrounds, and QA renders are local/cluster data and are ignored
by Git. Their manifests and split definitions are tracked. Never edit a published dataset
version in place; create a new version.

## Create an iteration

Every scientific iteration starts with one falsifiable hypothesis and normally changes one
training variable:

```powershell
python scripts\create_iteration.py synth `
  --hypothesis "Lower LR removes late validation-loss spikes" `
  --expected-change "PCK@5 improves by at least 1 point" `
  --set learning_rate=0.002
```

The command creates the config, resolved config, plan, code snapshot, manifest, Slurm files,
checkpoint/plot/artifact directories, and an empty decision record. It refuses to overwrite
an existing run or use an unverified dataset manifest.

Fine-tuning must name its parent checkpoint:

```powershell
python scripts\create_iteration.py ft `
  --parent runs/synth_001/checkpoints/best.pth `
  --hypothesis "Mixed real batches close the passthrough domain gap" `
  --expected-change "Real holdout PCK@5 improves by at least 5 points" `
  --set real_frac=0.3
```

Review `PLAN.md` and `config.resolved.json` before submission. A submitted or evaluated run
is immutable; a retry that trains again receives a new run ID.

## Evaluate and report

`scripts/evaluate.py` is the sole reader of the frozen real holdout. Its canonical output is
`runs/<id>/metrics.json`. Then run:

```powershell
python scripts\update_evaluations.py --run synth_001
```

This generates the run's `evaluation.md` and regenerates `runs/EVALUATIONS.md`. Record the
diagnosis and next action in `decision.json`; do not hand-edit the generated master table.

Only a real-holdout PASS may be promoted into `releases/` and deployed to Unity. Promotion
must include both `model.onnx` and `model_provenance.json`.

## Legacy hand-run compatibility

Running `scripts/train.py` without `RKT_CONFIG` or `RKT_RUN_DIR` still reads the versioned
synthetic dataset and writes the historical flat `checkpoints/` layout. Existing checkpoint
paths are referenced by `baseline_000` rather than duplicated into the new run layout.

## the institutional HPC cluster

See [cluster/README.md](cluster/README.md) and
[CLUSTER_TRAINING_GUIDE.md](CLUSTER_TRAINING_GUIDE.md). The important lifecycle boundary is:

- `/scratch/$USER` is active, purgeable workspace.
- `/scratch.local` is optional per-job staging and is cleared after the job.
- `/projects/<group>` or the local workstation holds durable dataset/release copies.
- Bulk transfers target `<DTN_HOSTNAME>`, not a login node.
