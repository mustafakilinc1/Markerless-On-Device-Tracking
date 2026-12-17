"""adb helpers (device prep, SPEC section 9)."""
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from .common import BRIDGE_PORT, EXPERIMENT_APP_ID

ACTIVITY = "com.unity3d.player.UnityPlayerGameActivity"


class Adb:
    def __init__(self, serial=None, adb="adb"):
        self.serial = serial
        self.adb = adb

    def base(self):
        return [self.adb] + (["-s", self.serial] if self.serial else [])

    def run(self, *args, timeout=60, check=False):
        r = subprocess.run(self.base() + list(args), capture_output=True, text=True,
                           timeout=timeout, encoding="utf-8", errors="replace")
        if check and r.returncode != 0:
            raise RuntimeError(f"adb {' '.join(args)} failed: {r.stdout}{r.stderr}")
        return r

    def shell(self, cmd, timeout=60):
        return self.run("shell", cmd, timeout=timeout).stdout.strip()

    def devices(self):
        out = subprocess.run([self.adb, "devices"], capture_output=True, text=True).stdout
        return [l.split()[0] for l in out.splitlines()[1:] if l.strip().endswith("device")]

    def resolve_serial(self):
        if self.serial:
            return self.serial
        d = self.devices()
        if len(d) != 1:
            raise RuntimeError(f"expected exactly one adb device, found {d}; pass --serial")
        self.serial = d[0]
        return self.serial

    # --- prep -----------------------------------------------------------------------
    def wake(self):
        self.shell("input keyevent KEYCODE_WAKEUP")

    def prox_close(self):
        self.shell("am broadcast -a com.oculus.vrpowermanager.prox_close")

    def automation_disable(self):
        self.shell("am broadcast -a com.oculus.vrpowermanager.automation_disable")

    def install(self, apk):
        self.run("install", "-r", "-d", str(apk), timeout=600, check=True)

    def requested_permissions(self, app_id=EXPERIMENT_APP_ID):
        """Permissions listed under 'requested permissions:' in dumpsys package."""
        out = self.shell(f"dumpsys package {app_id}", timeout=60)
        perms, on = [], False
        for line in out.splitlines():
            s = line.strip()
            if s.startswith("requested permissions:"):
                on = True
                continue
            if on:
                if s.endswith(":") or not s:       # next section ("install permissions:" ...)
                    break
                m = re.match(r"([\w.]+)", s)
                if m:
                    perms.append(m.group(1))
        return perms

    def grant_permissions(self, app_id=EXPERIMENT_APP_ID):
        """pm grant every requested permission; non-runtime ones are refused and ignored."""
        granted, refused = [], []
        for p in self.requested_permissions(app_id):
            r = self.run("shell", f"pm grant {app_id} {p}")
            (refused if (r.stdout + r.stderr).strip() else granted).append(p)
        return {"granted": granted, "refused": refused}

    def start(self, app_id=EXPERIMENT_APP_ID):
        return self.shell(f"am start -S -n {app_id}/{ACTIVITY}")

    def stop(self, app_id=EXPERIMENT_APP_ID):
        self.shell(f"am force-stop {app_id}")

    def forward(self, port=BRIDGE_PORT):
        self.run("forward", f"tcp:{port}", f"tcp:{port}", check=True)

    def pull(self, device_path, local_path):
        """Pull a device file or directory to exactly local_path."""
        local_path = Path(local_path)
        local_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=local_path.parent) as tmp:
            self.run("pull", device_path.rstrip("/"), tmp, timeout=600, check=True)
            got = list(Path(tmp).iterdir())
            if not got:
                raise RuntimeError(f"pull of {device_path} produced nothing")
            src = got[0]
            if local_path.exists():
                if local_path.is_dir():
                    shutil.rmtree(local_path)
                else:
                    local_path.unlink()
            shutil.move(str(src), str(local_path))
        return local_path

    # --- device hygiene / camera mode ----------------------------------------------------
    OTHER_APP_PREFIXES = ("com.unity.anon.mrneuroarm.", "com.anon.i2care", "com.unity.i2care")
    PRODUCTION_APP = "com.unity.anon.mrneuroarm.vpatient"

    def files_dir(self, app_id):
        return f"/sdcard/Android/data/{app_id}/files"

    def stop_other_apps(self, keep=EXPERIMENT_APP_ID):
        """Passthrough camera 51 is single-client: force-stop every sibling app that could hold it."""
        pk = self.shell("pm list packages", timeout=60)
        names = [l.split(":", 1)[1].strip() for l in pk.splitlines() if l.startswith("package:")]
        stopped = []
        for n in names:
            if n != keep and n.startswith(self.OTHER_APP_PREFIXES):
                self.shell(f"am force-stop {n}")
                stopped.append(n)
        return stopped

    def running_siblings(self, keep=EXPERIMENT_APP_ID):
        ps = self.shell("ps -A", timeout=30)
        out = set()
        for l in ps.splitlines():
            n = l.split()[-1] if l.split() else ""
            if n != keep and n.startswith(self.OTHER_APP_PREFIXES):
                out.add(n)
        return sorted(out)

    def setup_camera_mode(self, mode, app_id=EXPERIMENT_APP_ID):
        """production: copy the production app's camdirect.txt/camdirect_calib.json/camfps.txt.
        direct: camdirect.txt = fixed mode-3 line (+ production calib). mruk: remove camdirect.txt.
        Returns the files' resulting content for run.json. The app must be stopped when this runs."""
        dst, src = self.files_dir(app_id), self.files_dir(self.PRODUCTION_APP)
        names = ("camdirect.txt", "camdirect_calib.json", "camfps.txt")
        for n in names:
            self.shell(f"rm -f {dst}/{n}")
        if mode == "production":
            for n in names:
                self.shell(f"test -f {src}/{n} && cp {src}/{n} {dst}/{n}")
        elif mode == "direct":
            self.shell(f"echo '3 fps=60 yuv=0 flags=0 parity=30 cycle=20' > {dst}/camdirect.txt")
            self.shell(f"test -f {src}/camdirect_calib.json && cp {src}/camdirect_calib.json {dst}/camdirect_calib.json")
        elif mode != "mruk":
            raise ValueError(mode)
        return {"mode": mode, "files": {n: (self.shell(f"cat {dst}/{n} 2>/dev/null") or None) for n in names}}

    def setup_model(self, model, app_id=EXPERIMENT_APP_ID):
        """model_select.txt picks the detector's model at startup (ForearmKeypointDetector.ApplyModelSelection).
        None removes it (scene default). The app must be stopped when this runs."""
        path = f"{self.files_dir(app_id)}/model_select.txt"
        if model:
            self.shell(f"echo '{model}' > {path}")
        else:
            self.shell(f"rm -f {path}")
        return (self.shell(f"cat {path} 2>/dev/null") or "").strip()

    def clear_guardian(self):
        """Unworn headset: the Guardian 'Finding position in room' dialog pauses the app."""
        self.shell("setprop debug.oculus.guardian_pause 1")
        self.shell("input keyevent KEYCODE_WAKEUP")
