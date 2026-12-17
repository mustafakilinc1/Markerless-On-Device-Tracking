"""Small shared helpers: clocks, paths, json/csv, git."""
import csv
import hashlib
import json
import subprocess
import time
from pathlib import Path

RIG_DIR = Path(__file__).resolve().parent.parent          # Tools/ExperimentRig
PROJECT_ROOT = RIG_DIR.parent.parent                      # Unity project root
RUNS_DIR = PROJECT_ROOT / "ExperimentRuns"
EXPERIMENT_APP_ID = "com.unity.anon.mrneuroarm.experiment"
BRIDGE_PORT = 47811
DISPLAY_PORT = 47812

DISPLAY_LOG_FIELDS = ("seq,item_id,source,event,pc_utc_ns,hold_ms,gt_angle_deg,gt_tip_x,gt_tip_y,"
                      "gt_mid_x,gt_mid_y,gt_hinge_x,gt_hinge_y,img_x,img_y,img_w,img_h,screen_w,"
                      "screen_h,src_path,level").split(",")


def now_ns():
    return time.time_ns()


def write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=str)


def read_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def read_csv(path):
    """List of dict rows; [] when missing."""
    p = Path(path)
    if not p.exists():
        return []
    with open(p, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def fnum(v, default=float("nan")):
    try:
        if v is None or v == "":
            return default
        return float(v)
    except (TypeError, ValueError):
        return default


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_info(cwd=PROJECT_ROOT):
    def run(*a):
        try:
            return subprocess.run(["git", *a], cwd=str(cwd), capture_output=True, text=True,
                                  timeout=20).stdout.strip()
        except Exception:
            return ""
    commit = run("rev-parse", "HEAD")
    dirty = bool(run("status", "--porcelain", "--untracked-files=no"))
    return {"commit": commit, "dirty": dirty, "branch": run("rev-parse", "--abbrev-ref", "HEAD")}
