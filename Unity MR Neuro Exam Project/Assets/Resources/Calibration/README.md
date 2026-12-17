# Baked limb calibration

`arm.json` and `leg.json` in this folder are loaded from `Resources/Calibration` as the LAST fallback
(see `LimbCalibrationStore`). Priority at startup:

1. Values saved on the headset in PlayerPrefs (a device you calibrated keeps its own values).
2. `Application.persistentDataPath/calibration/<arm|leg>.json`
   (adb: `/sdcard/Android/data/<package>/files/calibration/`).
3. The files in this folder (baked into the APK).

## Bake workflow
1. Calibrate on the headset (ALIGN, scale slider, offsets) and press Save / Calibration Done. The app writes
   `arm.json` and `leg.json` (ALIGN also writes them automatically).
2. In the Editor run **Tools > Calibration > Pull From Headset (adb)**. It runs `adb pull` of that folder into
   this folder and refreshes the AssetDatabase.
3. Commit the two JSON files and rebuild the APK. A freshly installed or cleared headset now starts with
   that calibration (arm scale, display offsets, taught landmarks, probe tip, leg pose relative to the arm).

The arm's ROOM placement (the four corner anchors, RobotBase display offsets) is room-specific and is not stored
or baked; it stays in the anchor store.

## Vision sweep block (BLE mapping)
`arm.json` / `leg.json` may also hold a `hasVisionSweep` block written by the headset's **Sweep Calibrate** button
(vision tracking on, BLE tracking off: right-A at both ends, then a few slow sweeps). It stores the BLE raw->model
scale/offset (`sweepBleMultiplier`, `sweepBleOffset`) and the vision range (`sweepVisionMinDeg/MaxDeg`), which becomes the
limb's angle limits. It is applied on startup after the old Calibrate BLE mapping and overrides it. Device PlayerPrefs
(`MRTrainer.VisionSweep.<arm|leg>.*`) win over the JSON files. Raw sweep logs go to `calibration_logs/` (not baked).
