<#
.SYNOPSIS
  Pull an arm-demo session off the Quest and print the poster numbers.

.DESCRIPTION
  One command after the on-headset steps in scripts/ARM_DEMO_METRICS.md:
    1. adb pull real_captures_full/ and calibration/ from the app, plus a logcat dump
    2. scripts/arm_demo_metrics.py (ingest, score both cameras, live angle, device rates)
    3. print the four poster tiles from metrics.json, with their definitions

  A demo session is new data no model has trained on, so the whole session is held out
  and is scored with --split all.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\arm_demo_collect.ps1
.EXAMPLE
  # Re-score an earlier pull without touching the headset
  powershell -ExecutionPolicy Bypass -File scripts\arm_demo_collect.ps1 -OutDir D:\data\RobotKeypointTraining\arm_demo_2026-10-24_1500 -SkipPull
#>
param(
    [string]$Package = "com.unity.anon.mrneuroarm.vpatient",
    [string]$Model = "ft_014_epoch3_onnx\model.onnx",
    [string]$OutDir = "",
    [string]$Python = "C:\Users\anonuser\AppData\Local\Python\bin\python.exe",
    [switch]$SkipPull
)

$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
if (-not $OutDir) { $OutDir = Join-Path $repo ("arm_demo_" + (Get-Date -Format "yyyy-MM-dd_HHmm")) }
New-Item -ItemType Directory -Force $OutDir | Out-Null
if (-not (Test-Path $Model)) { throw "Model not found: $Model" }

# ── 1. Pull ─────────────────────────────────────────────────────────────
if (-not $SkipPull) {
    # A wedged adb server hangs every call (and freezes the Unity Editor's splash screen).
    $devices = adb devices | Select-String "\tdevice$"
    if (-not $devices) { throw "No headset found by adb. Plug it in, allow USB debugging, or run: taskkill /F /IM adb.exe" }

    $remote = "/sdcard/Android/data/$Package/files"
    Write-Host "Pulling captures from $remote ..."
    adb pull "$remote/real_captures_full" "$OutDir"
    if ($LASTEXITCODE -ne 0) { throw "adb pull real_captures_full failed. Was Capture turned on in this session?" }
    adb pull "$remote/calibration" "$OutDir"
    if ($LASTEXITCODE -ne 0) { Write-Warning "No calibration/ folder: run Calibrate Vision for the live angle error." }
    # -d dumps and exits; the log only covers this session if you ran 'adb logcat -c' before it.
    adb logcat -d -v time | Out-File -Encoding utf8 (Join-Path $OutDir "headset.log")
}

$captures = Join-Path $OutDir "real_captures_full"
if (-not (Test-Path $captures)) { throw "No $captures. Pull first (drop -SkipPull)." }
$sessions = Get-ChildItem $captures -Directory -Filter "session_*"
Write-Host ("Sessions: " + (($sessions | ForEach-Object Name) -join ", "))

# ── 2. Score ────────────────────────────────────────────────────────────
$metrics = Join-Path $OutDir "metrics.json"
$pyArgs = @("scripts\arm_demo_metrics.py", "--model", $Model, "--captures", $captures,
            "--split", "all", "--secondary", "--out", $metrics)
$log = Join-Path $OutDir "headset.log"
if (Test-Path $log) { $pyArgs += @("--log", $log) } else { Write-Warning "No headset.log: no latency/rates." }
if (Test-Path (Join-Path $OutDir "calibration\vision_cal_*.csv")) {
    $pyArgs += @("--cal-csv", (Join-Path $OutDir "calibration\vision_cal_*.csv"))
}
& $Python $pyArgs
if ($LASTEXITCODE -ne 0) { throw "arm_demo_metrics.py failed (exit $LASTEXITCODE)" }

# ── 3. Poster tiles ─────────────────────────────────────────────────────
$r = Get-Content $metrics -Raw | ConvertFrom-Json
function Pct($x) { if ($null -eq $x) { "n/a" } else { "{0:P0}" -f $x } }
function Deg($x) { if ($null -eq $x) { "n/a" } else { ("{0:F1}" -f $x) + [char]0xB0 } }

$primary = $null
foreach ($p in $r.frames.PSObject.Properties) { $primary = $p.Value }
$secondary = @()
if ($r.secondary) {
    foreach ($p in $r.secondary.PSObject.Properties) {
        if ($p.Value.all) {
            $p.Value | Add-Member -NotePropertyName session -NotePropertyValue (Split-Path $p.Name -Leaf)
            $secondary += $p.Value
        }
    }
}

# Frame-weighted over both cameras: the poster quotes "held-out real frames, both cameras".
$n = 0; $pck = 0.0; $mae = 0.0; $nAngle = 0
$sets = @()
if ($primary) { $sets += $primary }
foreach ($s in $secondary) { $sets += $s.all }
foreach ($f in $sets) {
    $n += $f.n_frames; $pck += $f.pck5 * $f.n_frames
    if ($f.angle) { $mae += $f.angle.mae_deg * $f.n_frames; $nAngle += $f.n_frames }
}
$pckAll = if ($n) { $pck / $n } else { $null }
$maeAll = if ($nAngle) { $mae / $nAngle } else { $null }
$latency = if ($r.device -and $r.device.vision_on) { $r.device.vision_on.end_to_end_ms_avg } else { $null }
$live = if ($r.live_angle -and $r.live_angle.passed_runtime_gates) { $r.live_angle.passed_runtime_gates.mae_deg } else { $null }

Write-Host ""
Write-Host "================ POSTER TILES ================"
Write-Host ("Keypoints within 5 px  : {0}   ({1} frames, both cameras)" -f (Pct $pckAll), $n)
if ($primary) { Write-Host ("   primary camera      : {0}   (n={1})" -f (Pct $primary.pck5), $primary.n_frames) }
foreach ($s in $secondary) {
    Write-Host ("   {0} camera, {1} : {2}   (n={3})" -f (@($s.build.camera) -join "/"), $s.session, (Pct $s.all.pck5), $s.all.n_frames)
}
Write-Host ("Mean angle error       : {0}   (network angle vs encoder, same frames)" -f (Deg $maeAll))
Write-Host ("   live on headset     : {0}   (Calibrate Vision CSV, frames that passed runtime gates)" -f (Deg $live))
Write-Host ("Vision latency         : {0}" -f $(if ($null -eq $latency) { "n/a (no [TrackingPerf] lines with vision on in headset.log)" } else { "{0:F0} ms (dispatch -> readback, Quest)" -f $latency }))
Write-Host  "Manual labels          : 0     (labels come from the encoder + anchored 3DGS arm)"
Write-Host "=============================================="
Write-Host "Before quoting: open $OutDir\arm_demo_work\secondary\*\qa\ and check every circle sits on the arm."
Write-Host "A session far below the others (or with a one-direction px bias in metrics.json) has an alignment problem: drop it."
Write-Host "Full report: $metrics"
