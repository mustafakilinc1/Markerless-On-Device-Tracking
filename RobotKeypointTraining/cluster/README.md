# the institutional HPC cluster operations

These templates implement the repository's structured iteration contract and the ICC
operational constraints documented by <HPC_CENTER>.

## Storage lifecycle

- `/scratch/$USER/RobotKeypointTraining` is the active workspace. ICC scratch has a
  10 TB/user quota, no inode quota, no snapshots, and a daily purge of files not accessed
  for 30 days. It must not be the only copy of a dataset, passing checkpoint, or release.
- `/projects/<group>/...` is the preferred persistent cluster-side home when the allocation
  includes project storage. Otherwise, the local workstation is authoritative and datasets
  are restaged to scratch as needed.
- `/scratch.local` is compute-node-local, varies in size, and is cleared after the job.
  `stage_datasets.sh` uses it opportunistically for the many small training files and falls
  back to shared storage when capacity is insufficient.

Official reference: [ICC Storage and Data Guide](https://<CLUSTER_DOCS_HOST>/systems/icc/en/latest/user_guide/storage_data.html).

## Real-capture data classification

ICC Research Storage does not permit HIPAA or personally identifiable health data. Before
uploading `datasets/real/`, confirm the captures are authorized for ICC storage and contain
no patient identifiers or protected health information. If they do, stop and use an
institutionally approved environment instead of this workflow.

## Transfers and login nodes

Use `<DTN_HOSTNAME>` for `scp`, `sftp`, or `rsync` transfers. Login nodes
are for editing, building, submitting, and brief monitoring only. ICC automatically kills
login-node work after 30 accumulated CPU minutes and may kill excessive identical processes.
Run dataset hashing, archive creation, evaluation, and training through Slurm or locally.

Official references: [Data transfer](https://<CLUSTER_DOCS_HOST>/en/latest/common/transfer.html)
and [Running jobs](https://<CLUSTER_DOCS_HOST>/systems/icc/en/latest/user_guide/running_jobs.html).

## Submission

Create an iteration locally or on the cluster repository:

```bash
python scripts/create_iteration.py synth \
  --hypothesis "Reducing LR will remove late loss spikes" \
  --expected-change "Holdout PCK@5 improves by at least 1 point" \
  --set learning_rate=0.002
```

Review its plan and resolved config, then submit from the repository root:

```bash
JOB=$(sbatch --parsable runs/synth_001/job/submit.sbatch)
printf '%s\tsynth_001\ttrain\t%s\tSUBMITTED\n' "$JOB" "$(date -Is)" >> runs/jobs.tsv
```

The templates request one GPU, 16 CPUs, and 32 GB RAM; load `python/3.11.11`; run a CUDA
preflight; capture Slurm metadata; and write outputs only into the iteration. Confirm the
partition's available GPU resources with the `sinfo` command in the ICC Running Jobs guide
before changing GPU constraints.
