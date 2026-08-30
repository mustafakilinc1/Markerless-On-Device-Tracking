# Pre-registration: photometric fidelity vs. pose coverage in 3DGS-derived training data

**Registered 2026-08-26, before synth_011 and synth_012 are run.**
Two of the four cells (synth_007, synth_009) already exist and were run for other
reasons; they are re-scored here under a protocol neither was selected against.

The point of writing this down first is narrow and specific: the prediction below
says that the cell scoring best on every metric currently in use will *lose*. If
that is only written after the runs land, it is a rationalization. Written before,
it is a result.

---

## The claim under test

For 3DGS-derived synthetic training data, **photometric fidelity should be matched
to the real domain while geometric and pose coverage should deliberately exceed
it.** These are separable axes, and conflating them is the failure mode.

3DGS gives photorealistic novel views of a real object. The natural instinct is to
spend that fidelity matching the real capture distribution as tightly as possible —
photometric calibration, empirical pose replay, jitter driven toward zero. The
claim is that doing so on the *pose* axis converts a photorealism advantage into a
diversity deficit.

This cuts against the prevailing framing of sim-to-real as primarily a photometric
problem.

## What motivated it

Measured, not hypothesised:

| | |
|---|---|
| Real operating range (v002, n=3,230) | 0.0° to −132.4° |
| Synthetic training support (v003) | −103.2° to −68.8° — 34°, i.e. **24% of the range** |
| Median real frame | −63.3°, i.e. **outside** the trained window's upper bound |
| synth_009 synthetic val MAE / PCK@5 | 4.36° / 94.3% |
| synth_009 on device vs BLE (n=24 aligned) | 22.6° MAE |
| Device fit | θ̂ = −0.308·θ − 42.0 → **retained gain 0.31** |

The entire extension half of the range — every straight-arm pose — was absent from
training, not merely under-sampled. A regressor asked to extrapolate ~4× beyond its
support returns compressed output, which is exactly what the 0.31 retained gain and
the 41.5° extension bias are.

## Design

Two axes, one binary factor each. Everything else — splat asset, output geometry,
background bank, frame count, hyperparameters — held fixed.

| | **Narrow pose (v003)** | **Wide pose (v004)** |
|---|---|---|
| **Calibrated** | `synth_007` ✓ done | `synth_011` to run |
| **Raw** | `synth_009` ✓ done | `synth_012` to run |

- **Pose axis.** Narrow = the `ApplyReferenceBank100kPreset` settings (±2.7° azimuth,
  ±10.1° elevation, reference-matched hinge, zero translation/rotation/crop jitter).
  Wide = `ApplyWideCoveragePreset`: −145…5° uniform hinge, ±28° azimuth, ±22°
  elevation, 0.6–1.6× distance, 2 cm jitter, 4° rotation jitter, 20% crop jitter, 8%
  full-sphere tail, 60% empirical poses. Both presets live in
  `SyntheticKeypointDataGenerator.cs` in the Unity project, and the wide one is
  literally the narrow one with only the pose block overridden.
- **Photometric axis.** Calibrated = the reference-bank photometric match.
  Raw = the uncalibrated bank.

## Primary metric

**Retained gain** against real BLE ground truth — `scripts/evaluate_real_angle.py`,
gate config `configs/evaluation_gate_real_angle.json`. Not PCK.

PCK is structurally blind to the failure being studied: it asks whether keypoints
land within N pixels, which stays true while the predicted angle is systematically
shrunk toward the middle of the trained support. Synthetic val MAE is worse than
blind — under the old frame-level split it was scored on near-duplicates of training
frames.

Secondary, reported for every cell: real-angle MAE overall and per decile, per-decile
training support, and synthetic val PCK@5 under the **group-wise** split.

## Prediction (falsifiable, registered in advance)

1. **The pose axis dominates the photometric axis.** The narrow→wide contrast moves
   retained gain by more than the raw→calibrated contrast does, in both rows.
2. **Calibrated-narrow (`synth_007`) does not win** — the cell that scores best on
   every metric currently in use is not the best model on real data.
3. Both wide cells clear retained gain ≥ 0.85; neither narrow cell does.
4. Re-scoring `synth_009` under the group-wise split drops its synthetic val PCK@5
   materially below 94.3%. **That drop is the protocol working, not a regression.**

### What would falsify it

- Wide cells fail to beat narrow cells on retained gain → pose coverage was not the
  binding constraint, and the 0.31 gain has another cause.
- The photometric contrast moves retained gain as much as the pose contrast → the
  axes are not separable in the way claimed, and the "match photometrics, exceed
  geometry" rule has no support.
- `synth_007` wins outright → the current metric set was right and this whole
  remediation is misdirected.

## Order of operations

The gates must be in place before any number from a wide run is interpreted,
otherwise the widened dataset gets scored by the same instrument that certified the
narrow one at 94.3%.

1. **P2 landed** — group-wise split (`dataset.py`) and the real-angle gate
   (`evaluate_real_angle.py`). Done.
2. **Re-score `synth_007` and `synth_009`** on both protocols. Their existing
   `metrics.json` numbers came from the frame-level split and are not comparable.
3. **Generate v004-wide** in Unity (`ApplyWideCoveragePreset`), build its manifest,
   verify the label histogram spans −145…5 with no decile under 3%.
4. **Register `synth_011` / `synth_012`** with `create_iteration.py`, pasting the
   relevant prediction above into `--hypothesis` and `--expected-change`.
5. Run, then score all four cells on the same real gate.

## Notes on interpretation

- v003 is **not** a mistake to be corrected. It is the control arm. Do not regenerate
  or overwrite it; `ApplyReferenceBank100kPreset` is retained in the Unity generator
  for exactly this reason and is labelled as the control in the generator window.
- synth_007 and synth_009 were not run as part of this design. They are re-used
  observational cells, and the study is quasi-experimental on that half. Any
  difference in their training setup beyond the photometric axis is a confound and
  should be recorded in their `decision.json` when they are re-scored.
