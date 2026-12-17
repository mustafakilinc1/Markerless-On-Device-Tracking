# Experiment rig (PC side)

Contract: `SPEC.md`. Python: `C:\Users\anonuser\AppData\Local\Python\bin\python.exe` (below `py` = that exe).
Needs numpy, opencv, pygame-ce, matplotlib. Run from this directory. Outputs go to `ExperimentRuns/` (gitignored).

```
py make_playlist.py --dataset v003 --n 60 --hold-ms 500 --seed 1 --out playlists/v003_holdout.json   # frozen holdout, 10-deg strata
py make_playlist.py --sim --angles -20,-60,-100 --views front --sweep -10:-130:30 --out playlists/sim.json
py clock_sync.py --method adb --out sync.json            # --method both needs the bridge (adb forward tcp:47811)
py frame_player.py --playlist playlists/v003_holdout.json --out display_log.csv [--windowed --size 1280x720] [--screen-index 1]
py run_experiment.py --name ft016_scene --playlist playlists/v003_holdout.json --apk <exp.apk> --install \
     --condition 2 --set TrackedCrop.enabled=true --baseline <run_id> --notes "..."
py run_experiment.py --name smoke --playlist pl.json --mock --windowed      # no device: mock bridge + synthetic session
py analyze_run.py ExperimentRuns/<run_id> [--baseline <run_id>] [--d2c-ms 85] [--ledger]   # also on a copied run dir
py tests/test_analysis.py                                                    # synthetic-truth tests
```

Esc aborts the player cleanly. Put the headset (not worn, prox sensor faked) facing the screen so it sees the
whole display; the report starts with a loud `SCREEN NOT IN VIEW` flag if the start sync burst is not seen by
the luma probe (exit code 2 from `run_experiment.py`).

Layout: `rig/layout.py` (screen layout, ArUco tiles, and the 16-bit code layout for decoders).
Marker PNGs: `assets/aruco_4x4_50_id{0..3}.png`. Mock bridge: `tests/mock_bridge.py`.
`--display unity` sends `{"cmd":"play","playlist":..,"display_log":..}` to localhost:47812 and polls `{"cmd":"status"}`
until `state=="done"`.

Camera / sync options: `--camera-mode production|direct|mruk` (production copies the vpatient app's camdirect files; recorded in run.json),
`--vision on|off`, `make_playlist.py --sync-style arm` (use it in camera mode 3, where luma is unavailable). Device prep force-stops every
sibling `com.unity.anon.mrneuroarm.*` / i2care app (passthrough camera is single-client), clears the Guardian pause and checks the app's frame counter advances.

## Unity sim display

Plays `sim` / `sim_sweep` playlist items (3DGS robot arm rendered with the dataset generator's Quest 4:3 projection and
participant view sector, GT keypoints from its `ProjectKeypoints`) on the same screen contract as `frame_player.py`.
Scene `Assets/Scenes/Experiment/Experiment Arm Display.unity` is generated (never hand-edit):
`Tools/Experiment/Rebuild Arm Display Scene` or batch
`unity run . -- -executeMethod Experiment.EditorTools.ExperimentDisplaySceneBuilder.BuildBatch` (Editor must be closed).
Code: `Assets/Scripts/Experiment/ExperimentArmDisplay.cs` (+ `ExperimentDisplayLayout.cs`, `ExperimentSimArmRig.cs`,
`Editor/ExperimentDisplayFullscreen.cs`).

Start / drive / stop (Editor open on the project; `U` = `unity command --project-path "D:\data\Unity MR Neuro Exam Project" --no-banner --no-pager --non-interactive`):
```
U open_scene --path "Assets/Scenes/Experiment/Experiment Arm Display.unity"
U editor_play                                   # wait ~15 s until port 47812 answers {"cmd":"status"}
U menu --path "Tools/Experiment/Display Fullscreen On"   # borderless popup Game view over the whole 3440x1440 display
py run_experiment.py --name sim --playlist sim.json --display unity [--mock --port 47911]
U menu --path "Tools/Experiment/Display Fullscreen Off"; U editor_stop
```
(`unity open .` first if no Editor is running; wait for `unity status` to list the project.)
Do not pose the arm before the scene's Start() ran: the display ignores commands for the first 5 frames.

TCP 127.0.0.1:47812, newline JSON: `ping` (pc_utc_ns), `status` (state idle|playing|done|error, seq, item_id, error, fps),
`play` {playlist, display_log, debug_markers?}, `stop` (aborts; log gets an `end` row with src_path=aborted),
`show` {hinge_deg, view, debug_markers?} (static preview, no log), `set` {debug_markers, background_gray, clear}.

Playlist extras (Unity only): `view` = `front` | combos of `left right high low near far` joined by `_` | `random[:seed]`
(seeded by item id) | `{azimuth_deg, elevation_deg, distance_m}` (absolute, missing keys = front). Sector = real Quest
participant sector (front az 13.61, el 50.63, +-2.72 / +-10.13 deg, 0.352-0.528 m; the scene's own serialized sector is
stale and is overridden at runtime). `sync.style` `flash` (default) or `arm` (first sim item vs black). `background`
`{gray:128, folder:"..."}` (folder = per-item seeded image behind the arm; untested). Sweeps log one `show` row per
presented frame with a new seq (code strip) each frame; `hold_ms` = frame interval. Blink schedule is a bit-exact port of
Python `random.Random(seed).randint`.

pc_utc_ns is stamped with `ExperimentClock.UtcNs` in `WaitForEndOfFrame` of the frame whose OnGUI drew the change: after all
draw calls are issued, before the swap-chain present (true photon time is 1-2 frames later; constant, absorbed by the
sync-burst fit: mock run recovered 82.75 ms vs 83 ms truth). Hold times are accurate to about +-1 frame (~10 ms at ~100 Hz).
Debug GT markers (tip red, mid green, hinge blue) only with `debug_markers`. Close Windows toast notifications / enable
Do Not Disturb first: they draw over the popup (an Outlook toast appeared in the screenshots).
