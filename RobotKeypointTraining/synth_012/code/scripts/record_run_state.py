"""Atomically record Slurm state and environment details in a run manifest."""

import argparse
import json
import os
import platform
import socket
from datetime import datetime, timezone
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--state", required=True)
    parser.add_argument("--exit-code", type=int, default=None)
    args = parser.parse_args()

    manifest_path = args.run_dir.resolve() / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    slurm = manifest.setdefault("slurm", {})
    slurm.update({
        "job_id": os.environ.get("SLURM_JOB_ID"),
        "array_job_id": os.environ.get("SLURM_ARRAY_JOB_ID"),
        "array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
        "node_list": os.environ.get("SLURM_NODELIST"),
        "submit_dir": os.environ.get("SLURM_SUBMIT_DIR"),
        "state": args.state,
        "exit_code": args.exit_code,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    })
    manifest["status"] = args.state
    environment = {
        "hostname": socket.gethostname(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "slurm_cpus_per_task": os.environ.get("SLURM_CPUS_PER_TASK"),
        "slurm_mem_per_node": os.environ.get("SLURM_MEM_PER_NODE"),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    try:
        import torch
        environment.update({
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
            "gpu_names": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        })
    except ImportError:
        environment["torch"] = None
    manifest["environment"] = environment
    temp = manifest_path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    temp.replace(manifest_path)


if __name__ == "__main__":
    main()
