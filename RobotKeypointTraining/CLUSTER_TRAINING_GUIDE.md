# Keypoint Training on the the institutional HPC cluster — End-to-End Guide

Full loop: capture real frames from the Quest → label them → upload to the cluster →
train on synthetic → fine-tune on real → verify → deploy to Unity.

Written 2026-07-28 after debugging a run that silently trained nothing. The gotchas in
here are all things that actually bit, not hypotheticals.

**Paths used throughout**

| What | Where |
|---|---|
| Local training repo | `C:\Users\anonuser\Documents\GitHub\RobotKeypointTraining` |
| Unity project | `C:\Users\anonuser\Documents\GitHub\MR-Neuro-Exam-Task-Trainer---Unity6` |
| Cluster workspace | `/scratch/anonuser/RobotKeypointTraining` |
| Cluster login | `anonuser@cc-loginN.<CLUSTER_DOMAIN>` (N = 1–5) |
| Android package | `com.unity.mrtrainer.gsarm` |
| Bulk-transfer endpoint | `anonuser@<DTN_HOSTNAME>` |
| Synthetic dataset | `datasets/synthetic/v001/` |
| Real dataset | `datasets/real/v001/` |

---

## ICC storage and execution policy

The official ICC documentation defines the lifecycle used by this repository:

- `/scratch/anonuser` is active workspace with no snapshots. Files not accessed for 30
  days are purged and cannot be recovered. Keep the authoritative dataset and every
  passing release in `/projects/<group>/...` when project storage is available, or on the
  local workstation when it is not.
- `/scratch.local` exists only on the allocated compute node and is cleared after a job.
  Structured jobs stage datasets there when capacity permits, while checkpoints and logs
  continue writing to shared `runs/<id>/` storage.
- Use `<DTN_HOSTNAME>` for bulk `scp`, `sftp`, or `rsync`; do not move
  datasets through a shared login node.
- Login-node processes are limited to editing, building, submission, and brief monitoring.
  ICC may kill processes after 30 accumulated CPU minutes. Dataset hashing, archive
  creation, evaluation, and training belong on a compute node or the local workstation.
- ICC Research Storage does not permit HIPAA or personally identifiable health data.
  Confirm real captures are authorized and contain no patient identifiers before transfer.

References: [ICC storage](https://<CLUSTER_DOCS_HOST>/systems/icc/en/latest/user_guide/storage_data.html),
[running jobs](https://<CLUSTER_DOCS_HOST>/systems/icc/en/latest/user_guide/running_jobs.html),
and [data transfer](https://<CLUSTER_DOCS_HOST>/en/latest/common/transfer.html).

## Structured iteration workflow

The `run_train.sh` and `run_finetune.sh` examples later in this guide explain the original
boilerplate and remain useful for troubleshooting. For loop work, generate immutable jobs:

```bash
python scripts/create_iteration.py synth \
  --hypothesis "LR 4e-3 to 2e-3 removes late loss spikes" \
  --expected-change "PCK@5 improves by at least 1 point" \
  --set learning_rate=0.002

JOB=$(sbatch --parsable runs/synth_001/job/submit.sbatch)
printf '%s\tsynth_001\ttrain\t%s\tSUBMITTED\n' "$JOB" "$(date -Is)" >> runs/jobs.tsv
```

The generated job executes its code snapshot, records Slurm metadata, and writes only under
that iteration. Do not edit or overwrite a submitted run.

---

## Stage 0 — One-time cluster setup

Only needed once, or after the venv breaks. **Read this even if the venv already exists** —
the failure mode is silent.

### Why the Python version matters

The cluster's default module is `python/3.13.2`. There is no torch/torchvision wheel for
cp313 on the cu124 index, so `pip install torchvision` walks backwards through versions
until it finds `torchvision-0.2.2.post3-py2.py3-none-any.whl` — a **universal wheel from
2018** that installs on any Python and reports success. That version has `transforms.py` as
a plain module instead of a `transforms/` package, so `torchvision.transforms.functional`
doesn't exist and `dataset.py` dies at import:

```
ModuleNotFoundError: No module named 'torchvision.transforms.functional';
'torchvision.transforms' is not a package
```

**Always `module load python/3.11.11`.** Never rely on the default.

### Build the venv inside a batch job

Login nodes reboot without warning. A half-written `pip install` leaves a corrupt venv, so
build it on a compute node where it can't be interrupted.

```bash
cd /scratch/anonuser/RobotKeypointTraining
cat > build_env.sh <<'SH'
#!/bin/bash
#SBATCH --job-name=build_env
#SBATCH --partition=<CPU_PARTITION>
#SBATCH --account=<SLURM_ACCOUNT>
#SBATCH --time=00:40:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=build_env_%j.log
#SBATCH --error=build_env_%j.err

set -euo pipefail
cd /scratch/anonuser/RobotKeypointTraining

module purge
module load python/3.11.11

rm -rf .venv
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt

python - <<'EOF'
import torch, torchvision
import torchvision.transforms.functional as F
major, minor = (int(x) for x in torchvision.__version__.split('.')[:2])
assert (major, minor) >= (0, 19), f"stale torchvision: {torchvision.__version__}"
print("BUILD OK:", torch.__version__, torchvision.__version__, F.gaussian_blur)
EOF
SH
sbatch build_env.sh
```

No GPU requested — installing wheels is CPU work. Check the result:

```bash
cat build_env_*.log     # want: BUILD OK: 2.6.0+cu124 0.21.0+cu124 <function gaussian_blur ...>
```

If it prints `0.2.2.post3`, the index URL didn't take. Stop and fix it before anything else.

### Which partition to use

Your accounts are `campusclusterusers`, `inkikim-ic`, and `<SLURM_ACCOUNT>`. The `-ic` ones
unlock the <INSTITUTION> Computes partitions, which are **not preemptible**:

| Partition | Account | Time limit | Use for |
|---|---|---|---|
| `<GPU_PARTITION>` | `<SLURM_ACCOUNT>` | 3 days | **All real training runs** |
| `ic-express` | `<SLURM_ACCOUNT>` | 8 h | Smoke tests — 1 idle H100, usually starts in seconds |
| `<CPU_PARTITION>` | `<SLURM_ACCOUNT>` | 3 days | CPU-only jobs (venv builds) |
| `secondary` | `campusclusterusers` | 4 h | Avoid — preemptible, waited 10 h once |
| `scavenger` | `campusclusterusers` | 1 day | Avoid — preemptible |

If `<SLURM_ACCOUNT>` runs out of credits, `sbatch` rejects immediately with an account error;
switch to `--account=inkikim-ic`.

---

## Stage 1 — Capture real frames from the headset

### On-device

In the Unity scene, select the **Forearm Keypoint Detector** component and enable:

- `captureRealFrames` = **true**
- `captureRealInterval` = `0.1` (below the ~0.27–0.3 s detector cycle, so the cycle is the
  real throttle)

Build and run. Every completed detection cycle writes a de-normalized 192×192 crop to
`persistentDataPath/real_captures/`:

```
real_captures/images/real_00000.png
real_captures/labels/real_00000.json     <- only when a fresh BLE hinge angle is available
```

Labels are auto-generated from the anchor-locked base pose + BLE angle via forward
kinematics, in the same schema as the synthetic generator. Frames captured without a fresh
BLE reading get **no** label and must be hand-labeled in Stage 2.

Move the arm through the full hinge range and vary viewing distance/angle. Distance
coverage matters — past failures were distance-dependent.

### Pull over adb

```bash
adb devices                                    # confirm the Quest is listed
adb shell pm list packages | grep mrtrainer    # confirm the package name
```

> The code comment in `ForearmKeypointDetector.cs` says `com.unity.mrtrainer.gs23`, but
> `ProjectSettings.asset` says `com.unity.mrtrainer.gsarm`. The comment is stale — trust
> `pm list packages`.

```bash
cd /c/Users/anonuser/Documents/GitHub/RobotKeypointTraining
adb pull /sdcard/Android/data/com.unity.mrtrainer.gsarm/files/real_captures/ ./datasets/real/v001/
```

Count what you got:

```bash
ls datasets/real/v001/images/*.png | wc -l
ls datasets/real/v001/labels/*.json | wc -l
```

A large gap between the two means most frames had no fresh BLE angle — check the BLE link
before capturing more.

**Clear the device between sessions** so counters restart and you don't re-pull old frames:

```bash
adb shell rm -rf /sdcard/Android/data/com.unity.mrtrainer.gsarm/files/real_captures
```

### Sanity-check the crops before investing in labeling

```powershell
.\.venv\Scripts\python.exe scripts\check_device_crop.py datasets\real\v001\images\real_00000.png
```

This runs the current `best.pth` against a real crop and tells you whether the model is
flat on real data (domain gap) versus broken by a runtime input bug. Do this **before**
labeling hundreds of frames.

---

## Stage 2 — Label the real frames

Only needed for frames without auto-labels, or to correct auto-labels.

```powershell
cd C:\Users\anonuser\Documents\GitHub\RobotKeypointTraining
.\.venv\Scripts\python.exe scripts\label_tool.py datasets\real\v001\
```

Click order is **tip → mid → hinge**. Keys:

| Key | Action |
|---|---|
| `s` | save and advance |
| `n` | skip — no visible arm (saves empty labels) |
| `r` | reset clicks on this frame |
| `←` / `→` | prev / next without saving |
| `q` / `Esc` | quit |

Progress auto-saves to `labels.json` in the capture dir, so you can quit and resume.
Output is one JSON per image in `labels/`, matching the synthetic schema.

---

## Stage 3 — Log in to the cluster

```bash
ssh anonuser@cc-login5.<CLUSTER_DOMAIN>
```

NetID password, then Duo (option `1` = push).

**Login nodes are interchangeable but not identical.** `/scratch`, `/u`, and `/projects`
are shared; **`/tmp` is local to each node**. Never stage a file in `/tmp` on one login
node and try to `scp` it from another — use `/scratch/anonuser/` for transfer staging.

If a node is down (`Connection refused`), use a different N. ICC schedules one login-node
reboot per weekday during the first full week of each month at 03:00 Central time
(`cc-login1` Monday through `cc-login5` Friday), plus unscheduled maintenance. Check the
ICC status page before assuming an SSH configuration problem.

---

## Stage 4 — Upload the dataset

The synthetic set is ~94k PNGs + ~96k JSONs. **Never `scp` that file-by-file** — per-file
overhead makes it take hours. Tar it into one stream.

### Full dataset (after regenerating in Unity)

Locally in PowerShell:

```powershell
cd C:\Users\anonuser\Documents\GitHub\RobotKeypointTraining
tar czf synthetic-v001.tgz -C datasets/synthetic/v001 images labels backgrounds qa splits manifest.json
scp synthetic-v001.tgz anonuser@<DTN_HOSTNAME>:/scratch/anonuser/RobotKeypointTraining/
```

### Real captures (small, for fine-tuning)

```powershell
tar czf real-v001.tgz -C datasets/real/v001 images labels splits manifest.json
scp real-v001.tgz anonuser@<DTN_HOSTNAME>:/scratch/anonuser/RobotKeypointTraining/
```

Install and verify both archives through a CPU batch job. Do not extract or hash the
300,000-file synthetic dataset on a login node:

```bash
cd /scratch/anonuser/RobotKeypointTraining
JOBINSTALL=$(sbatch --parsable cluster/install_datasets.sbatch)
echo "dataset install job $JOBINSTALL"
```

The installer refuses to overwrite populated version directories and verifies both content
hashes. Keep the archives until that job exits 0; then remove them or retain them in durable
project storage rather than relying on purgeable scratch.

To re-verify an already installed dataset later:

```bash
JOBVERIFY=$(sbatch --parsable cluster/verify_datasets.sbatch)
echo "dataset verification job $JOBVERIFY"
```

The job must exit 0 and report the same `content_sha256` stored in each manifest before a
training iteration is submitted.

### Keeping `scripts/` in sync

Verify rather than assume — the two sides drifted once:

```powershell
# local
cd C:\Users\anonuser\Documents\GitHub\RobotKeypointTraining\scripts ; sha256sum *.py | sort -k2
```
```bash
# cluster
cd /scratch/anonuser/RobotKeypointTraining ; sha256sum scripts/*.py | sort -k2
```

Push the ones that differ, then clear stale bytecode or Python may import the old modules:

```powershell
scp "C:/Users/anonuser/Documents/GitHub/RobotKeypointTraining/scripts/*.py" anonuser@<DTN_HOSTNAME>:/scratch/anonuser/RobotKeypointTraining/scripts/
```
```bash
rm -rf scripts/__pycache__
```

> **scp brace/glob expansion:** Windows OpenSSH 9.x uses SFTP mode, which does not invoke a
> remote shell, so `file{a,b,c}.png` is sent literally. Add `-O` to force the legacy
> protocol when you want remote-side expansion:
> `scp -O "host:/path/samples_epoch{001,040,080}.png" "$dst\"`

---

## Stage 5 — Synthetic training

### `run_train.sh`

```bash
#!/bin/bash
#SBATCH --job-name=robot_kp
#SBATCH --output=train_%j.log
#SBATCH --error=train_%j.err
#SBATCH --partition=<GPU_PARTITION>
#SBATCH --account=<SLURM_ACCOUNT>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00

set -euo pipefail
export PYTHONUNBUFFERED=1

module purge
module load python/3.11.11
source .venv/bin/activate

python - <<'EOF'
import torch, torchvision
import torchvision.transforms.functional as F
major, minor = (int(x) for x in torchvision.__version__.split('.')[:2])
assert (major, minor) >= (0, 19), f"stale torchvision: {torchvision.__version__}"
assert torch.cuda.is_available(), "no CUDA on this node"
print("preflight OK:", torch.__version__, torchvision.__version__,
      torch.cuda.device_count(), "gpus", flush=True)
EOF

python scripts/train.py
python scripts/export_onnx.py
```

**Every line of that boilerplate exists because it failed once:**

- `set -euo pipefail` — without it, `train.py` can crash and `export_onnx.py` still runs,
  re-exporting the **old** `best.pth` and printing `Exported ... Copy BOTH files`. A
  success message from a run that trained nothing.
- `export PYTHONUNBUFFERED=1` — stdout is block-buffered to a file (8 KB), so at ~120 bytes
  per epoch line the log stays empty until roughly epoch 55.
- `module load python/3.11.11` — don't inherit whatever the compute node defaults to.
- The preflight — catches a stale torchvision or a GPU-less node in 10 seconds instead of
  after the queue wait.

`--gres=gpu:1` is correct despite the 4×H100 comments in `train.py`. DataParallel *splits*
the batch across visible devices, so `BATCH_SIZE = 128` is an effective batch of 128 on 1
GPU or 4 — the `LEARNING_RATE = 4e-3` scaling stays valid either way. The model is ~782k
params and the run is data-loading bound; extra GPUs buy little and queue longer.

### Optional smoke test

Validates the environment on a real GPU in minutes rather than after a queue wait:

```bash
sed -e 's/^#SBATCH --partition=.*/#SBATCH --partition=ic-express/' \
    -e 's/^#SBATCH --time=.*/#SBATCH --time=00:10:00/' \
    -e '/^python scripts/d' run_train.sh > preflight.sh
sbatch preflight.sh
```

### Submit

```bash
cd /scratch/anonuser/RobotKeypointTraining
JOB=$(sbatch --parsable run_train.sh)
echo "job $JOB"
```

---

## Stage 6 — Monitor

### Job state watcher

```bash
cat > watch_job.sh <<'SH'
#!/bin/bash
JOB=${1:?usage: watch_job.sh JOBID}
prev=""
while :; do
  now=$(squeue -j "$JOB" -h -o "%T|%r|%M|%N" 2>/dev/null)
  [ -z "$now" ] && { echo "$(date '+%F %T')  left queue"; break; }
  [ "$now" != "$prev" ] && { echo "$(date '+%F %T')  $now"; prev="$now"; }
  [ -f "train_$JOB.log" ] && { echo "$(date '+%F %T')  log appeared"; break; }
  sleep 20
done
tail -F "train_$JOB.log" 2>/dev/null |
  while IFS= read -r l; do printf '%s  %s\n' "$(date '+%F %T')" "$l"; done
SH
chmod +x watch_job.sh
nohup ./watch_job.sh $JOB > watch_$JOB.txt 2>&1 &
tail -f watch_$JOB.txt
```

`Ctrl-C` stops your view, not the watcher or the job. Pending reasons decode as:
`Priority` = others ahead of you; `Resources` = you're next, waiting for a node to free.

### Progress via the filesystem

Works even without `PYTHONUNBUFFERED`, because these are real files:

```bash
RUN=runs/synth_001
watch -n 60 "ls -lt --time-style=long-iso $RUN/plots/samples_epoch*.png | head -5"
```

- `samples_epoch###.png` — written at epoch 1, then every 5
- `best.pth` / `best_pck.pth` — written on every val improvement

Use `long-iso` (not `+%H:%M:%S`) so leftovers from previous runs don't masquerade as
current progress.

### Expected performance

Reference run 9685068 on one A100, 84,593 train / 9,400 val:

```
~59 s/epoch  →  80 epochs ≈ 80 min
```

Both `best.pth` and `best_pck.pth` were still updating at epoch 11 — val loss and PCK
improving together is the healthy pattern.

### GPU utilization

```bash
srun --jobid=$JOB --overlap nvidia-smi
```

Low utilization means data-loader bound → raise `--cpus-per-task` and `NUM_WORKERS`.

---

## Stage 7 — Verify and download

**Verify before downloading.** This is the gate that failed last time.

```bash
cd /scratch/anonuser/RobotKeypointTraining
sacct -j $JOB --format=JobID,JobName,State,Start,End,Elapsed,ExitCode
RUN=runs/synth_001
cat "$RUN/artifacts/model_provenance.json"
tail -20 "$RUN/job/stdout_$JOB.log"
```

Requirements:

1. `State=COMPLETED` and `ExitCode=0:0`. `TIMEOUT` or `PREEMPTED` means training was cut
   short — `train.py` has **no resume path**, so you'd be restarting from zero (though
   `best.pth` from the last val improvement survives).
2. `source_weights_sha256` **differs from the previously deployed value**. Identical hash =
   the ONNX came from a stale checkpoint, not this run. The July 2026 incident was caught
   exactly this way: the "successful" export carried `6b3067ab3ae58ab1`, the same hash
   already sitting in Unity.

Then bundle and pull — one archive, one Duo prompt, staged on shared `/scratch`:

```bash
tar czf /scratch/anonuser/synth_001_$JOB.tgz runs/synth_001
ls -lh /scratch/anonuser/synth_001_$JOB.tgz
```

```powershell
$dst = "C:\Users\anonuser\Documents\GitHub\RobotKeypointTraining\_incoming"
mkdir $dst -Force
scp "anonuser@<DTN_HOSTNAME>:/scratch/anonuser/synth_001_JOBID.tgz" "$dst\"
tar xzf "$dst\synth_001_JOBID.tgz" -C "$dst"
```

Stage into `_incoming\` rather than over a local run. Review the manifest, metrics, and
hashes before copying the run into local `runs\`.

---

## Stage 8 — Fine-tune on real captures

In a structured run, `fine_tune.py` resumes from the explicit parent checkpoint, trains
mixed synthetic+real batches, early-stops on real-val PCK@5, saves
`checkpoints/fine_tuned.pth`, and exports `artifacts/model.onnx` with fresh provenance.

Defaults: `EPOCHS=20`, `LEARNING_RATE=1e-4`, `SYNTH_BATCH=8` + `REAL_BATCH=8` (~50% real),
`NUM_WORKERS=8`.

### `run_finetune.sh`

```bash
#!/bin/bash
#SBATCH --job-name=robot_kp_ft
#SBATCH --output=finetune_%j.log
#SBATCH --error=finetune_%j.err
#SBATCH --partition=<GPU_PARTITION>
#SBATCH --account=<SLURM_ACCOUNT>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00

set -euo pipefail
export PYTHONUNBUFFERED=1

module purge
module load python/3.11.11
source .venv/bin/activate

python - <<'EOF'
import torch, torchvision
import torchvision.transforms.functional as F
assert torch.cuda.is_available(), "no CUDA on this node"
print("preflight OK:", torch.__version__, torchvision.__version__, flush=True)
EOF

python scripts/fine_tune.py datasets/real/v001/ --epochs 20 --real-frac 0.5
```

Create a fine-tune iteration that names its synthetic parent; no checkpoint is overwritten:

```bash
python scripts/create_iteration.py ft \
  --parent runs/synth_001/checkpoints/best.pth \
  --hypothesis "Mixed real batches close the passthrough domain gap" \
  --expected-change "Real holdout PCK@5 improves by at least 5 points" \
  --set real_frac=0.3
JOBFT=$(sbatch --parsable runs/ft_001/job/submit.sbatch)
printf '%s\tft_001\tfinetune\t%s\tSUBMITTED\n' "$JOBFT" "$(date -Is)" >> runs/jobs.tsv
```

The synthetic loader dominates epoch time, so expect roughly the same per-epoch cost as
Stage 5 — 20 epochs in well under an hour.

### Watch for

- **Real-val PCK@5 climbing** — that's the early-stopping metric and the whole point.
- **Synthetic-val PCK collapsing** — catastrophic forgetting. Lower `--real-frac` to 0.3.
- A hinge-angle sign mismatch between BLE and the model silently voided an entire fine-tune
  set once. If real-val PCK refuses to move, verify the BLE angle convention before
  blaming the model.

Download the complete `runs/ft_001/` directory through the DTN as in Stage 7.

---

## Stage 9 — Check performance and deploy

### Read the curves

Pull `loss_curve.png`, `pck_curve.png`, and the sample grids (only written after the epoch
loop completes):

```bash
tar czf /scratch/anonuser/eval_$JOB.tgz \
  runs/synth_001/plots/loss_curve.png runs/synth_001/plots/pck_curve.png \
  runs/synth_001/run_info.json runs/synth_001/artifacts/model_provenance.json \
  runs/synth_001/plots/samples_epoch{001,020,040,060,080}.png
```

What each sample grid panel means:

| Panel | Content |
|---|---|
| Input | 192×192 de-normalized network input |
| Pred (avg) | mean of the 3 predicted 48×48 heatmaps |
| GT (avg) | mean of the 3 ground-truth heatmaps |
| Overlay | **currently misleading — see below** |
| Pred K0/K1/K2 | per-keypoint predicted heatmaps |

Healthy progression, from the reference run:

- **Epoch 1** — one diffuse blob, background structure leaking into `K0`
- **Epoch 5** — background suppressed to black, peaks separating, `K2` compact
- **Epoch 10** — `K1`/`K2` tight single-mode blobs; `K0` still an elongated crescent

`K0` converges last. If it's *still* a crescent by epoch 40, that keypoint is genuinely
ambiguous in the data rather than under-trained.

> **Known viz bug — the Overlay panel is wrong.** `train.py:215` calls `imshow(img)` then
> `imshow(gt_sum)` on the same axes. `img` is 192×192 and `gt_sum` is 48×48, so the second
> call resets the axes limits to 0–47: you see the **top-left quarter of the input, zoomed
> 4×**, with GT drawn at 1/4 of its true position. Training is unaffected (display only),
> but don't use that panel to judge alignment. Fix:
> ```python
> axes[0, 3].imshow(img)
> axes[0, 3].imshow(gt_sum, cmap="hot", alpha=0.5,
>                   extent=[0, img.shape[1], img.shape[0], 0])
> ```

### Test against real device crops

The number that actually matters — synthetic PCK can look great while the model is flat on
passthrough:

```powershell
cd C:\Users\anonuser\Documents\GitHub\RobotKeypointTraining
.\.venv\Scripts\python.exe scripts\check_device_crop.py datasets\real\v001\images\real_00042.png
```

### Deploy to Unity

Copy **both** files — the provenance JSON is how the Unity side knows which weights the
ONNX came from:

```powershell
$src = "C:\Users\anonuser\Documents\GitHub\RobotKeypointTraining\_incoming\checkpoints"
$dst = "C:\Users\anonuser\Documents\GitHub\MR-Neuro-Exam-Task-Trainer---Unity6\Assets\Training\checkpoints"
Copy-Item "$src\model.onnx","$src\model_provenance.json" $dst
```

Then in Unity, confirm the `ForearmKeypointDetector` provenance field picks up the new
hash, and check the console on first inference.

---

## Troubleshooting quick reference

| Symptom | Cause | Fix |
|---|---|---|
| `'torchvision.transforms' is not a package` | 2018 torchvision from cp313 wheel fallback | Rebuild venv with `python/3.11.11` |
| `libpython3.13.so.1.0: cannot open shared object file` | venv built against an unloaded module | `module load` the matching Python, or rebuild |
| Export "succeeds" after training crashed | missing `set -euo pipefail` | Add it; verify the provenance hash changed |
| Log file empty mid-run | stdout block-buffered | `export PYTHONUNBUFFERED=1`; meanwhile watch `samples_epoch*.png` mtimes |
| Job pending for hours | `secondary` is preemptible and last in line | Switch to `<GPU_PARTITION>` + `<SLURM_ACCOUNT>` |
| `scp` can't find `{a,b,c}` paths | Windows OpenSSH uses SFTP mode | Add `-O` |
| `tar: Cannot stat` in home dir | new session, `cd` didn't persist | `cd /scratch/anonuser/RobotKeypointTraining` first |
| Staged file missing after `scp` | `/tmp` is per-login-node | Stage in `/scratch/anonuser/` |
| `pip` itself fails to run | venv interpreter is broken | Fix Python before touching pip |

### Useful one-liners

```bash
squeue -u anonuser                                        # my jobs
squeue -j $JOB -o "%.10i %.12T %.10M %.10L %.20R"         # %L = time remaining
squeue -j $JOB --start                                    # estimated start
scancel $JOB                                              # cancel
sacct -j $JOB --format=JobID,State,Start,End,Elapsed,ExitCode,MaxRSS
sinfo -o "%20P %6a %12l %6D %10T %25G"                    # partitions + GPUs
sacctmgr -P show assoc user=$USER format=account,partition,qos
```
