using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Text;
using UnityEditor;
using UnityEngine;

/// <summary>
/// Re-runs <see cref="VisionBleCalibrationSolver"/> on a sweep file written by
/// <see cref="VisionBleCalibrator"/> on the headset (calibration/vision_cal_*.csv), so solver
/// changes can be checked against real device runs instead of synthetic data only.
///
/// The sweep file stores one row per vision observation with the BLE value interpolated at
/// its capture time, the gaps to the two bracketing BLE packets and the BLE rate. The two
/// bracketing packets are rebuilt from those (value ∓ rate × gap), which reproduces the
/// original pairing and interpolation-gap test. Packets between observations are not in the
/// file, so a latency search can only shift within the rebuilt samples.
/// </summary>
public static class VisionCalibrationReplay
{
    public sealed class Run
    {
        public string Path;
        public VisionCalibrationObservation[] Observations;
        public VisionBleSample[] Ble;
        public float[] BleAtCapture;   // BLE model angle (unclamped) at each observation's capture time
        public string RecordedVerdict;
    }

    [MenuItem("MR Trainer/Replay Vision Calibration Sweeps (Logs folder)")]
    public static void ReplayLogsFolder()
    {
        string dir = System.IO.Path.GetFullPath(System.IO.Path.Combine(Application.dataPath, "..", "Logs"));
        var files = new List<string>();
        if (Directory.Exists(dir))
            foreach (string f in Directory.GetFiles(dir, "vision_cal_*.csv", SearchOption.AllDirectories))
                if (!f.EndsWith("_tau.csv", StringComparison.OrdinalIgnoreCase)) files.Add(f);
        files.Sort(StringComparer.Ordinal);
        if (files.Count == 0) { Debug.LogWarning($"[VisionCalibrationReplay] No vision_cal_*.csv under {dir}"); return; }
        foreach (string f in files) Debug.Log(Report(Load(f), new VisionCalibrationSettings()));
    }

    /// <summary>
    /// Replays every sweep file in a folder on a worker thread (the solver is pure math and
    /// can take longer than the CLI's main-thread budget) and writes the reports to outFile.
    /// "DONE" is appended when finished.
    /// </summary>
    public static void ReplayFolderAsync(string folder, string outFile, params (string label, Func<VisionCalibrationSettings> make)[] variants)
    {
        File.WriteAllText(outFile, "");
        var files = new List<string>();
        foreach (string f in Directory.GetFiles(folder, "vision_cal_*.csv"))
            if (!f.EndsWith("_tau.csv", StringComparison.OrdinalIgnoreCase)) files.Add(f);
        files.Sort(StringComparer.Ordinal);
        if (variants == null || variants.Length == 0)
            variants = new (string, Func<VisionCalibrationSettings>)[] { ("default", () => new VisionCalibrationSettings()) };
        System.Threading.Tasks.Task.Run(() =>
        {
            try
            {
                foreach (var v in variants)
                {
                    File.AppendAllText(outFile, $"===== settings: {v.label} =====\n");
                    foreach (string f in files)
                        File.AppendAllText(outFile, Report(Load(f), v.make()) + "\n");
                }
            }
            catch (Exception e) { File.AppendAllText(outFile, "ERROR " + e + "\n"); }
            File.AppendAllText(outFile, "DONE\n");
        });
    }

    /// <summary>Solves one sweep file with the given settings and returns a readable report.</summary>
    public static string Report(Run run, VisionCalibrationSettings settings)
    {
        VisionCalibrationSolveResult r = VisionBleCalibrationSolver.Solve(
            run.Observations, run.Observations.Length, run.Ble, run.Ble.Length, settings);
        VisionCalibrationProfile p = r.Profile;
        var sb = new StringBuilder();
        sb.AppendLine($"[VisionCalibrationReplay] {System.IO.Path.GetFileName(run.Path)}: " +
                      $"{run.Observations.Length} observations, {run.Ble.Length} rebuilt BLE packets");
        sb.AppendLine($"  recorded on device: {run.RecordedVerdict}");
        sb.AppendLine($"  replay: verdict={p.verdict} reason={r.RejectReason} \"{p.rejection_reason}\"");
        sb.AppendLine($"  affine gain={p.gain:F3} bias={p.bias:F2} tau={p.latency_offset_sec:F3}s " +
                      $"holdout median {p.holdout_median_abs_identity:F2}->{p.holdout_median_abs_fitted:F2} " +
                      $"(improvement {p.holdout_improvement_fraction:P0}) p95 {p.holdout_p95_abs_identity:F1}->{p.holdout_p95_abs_fitted:F1}");
        sb.AppendLine($"  holdout yield {p.holdout_identity_yield:P0}->{p.holdout_fitted_yield:P0} max gap " +
                      $"{p.holdout_identity_max_gap_sec:F2}->{p.holdout_fitted_max_gap_sec:F2}s signed bias " +
                      $"{p.holdout_signed_bias_identity:+0.0;-0.0}->{p.holdout_signed_bias_fitted:+0.0;-0.0} " +
                      $"n fit/holdout {p.fit_sample_count}/{p.holdout_sample_count} noise {p.noise_std_deg:F1} inliers {p.inlier_count}");
        sb.AppendLine($"  curve: applied={p.curve_applied} holdout median={p.curve_holdout_median_abs:F2} " +
                      $"reason=\"{p.curve_rejection_reason}\" local gain {p.curve_min_local_gain:F2}..{p.curve_max_local_gain:F2} " +
                      $"global {p.curve_global_gain:F2} raw {p.curve_raw_min_deg:F0}..{p.curve_raw_max_deg:F0}");
        if (p.curve_knots_raw_deg != null && p.curve_knots_raw_deg.Length > 0)
        {
            sb.Append("  curve knots (raw: correction/support):");
            for (int i = 0; i < p.curve_knots_raw_deg.Length; i++)
            {
                float k = p.curve_knots_raw_deg[i];
                if (k < p.curve_raw_min_deg - 10f || k > p.curve_raw_max_deg + 10f) continue;
                int support = p.curve_knot_support != null && i < p.curve_knot_support.Length ? p.curve_knot_support[i] : 0;
                sb.Append($" {k:F0}:{p.curve_correction_deg[i]:+0.0;-0.0}/{support}");
            }
            sb.AppendLine();
        }
        sb.Append(ScoreByBin(run, p, settings, holdoutOnly: true));
        return sb.ToString();
    }

    /// <summary>
    /// Error of the profile's correction against BLE, per 20° BLE bin, on observations that
    /// passed the runtime gates (what the user would actually see), holdout part only.
    /// </summary>
    public static string ScoreByBin(Run run, VisionCalibrationProfile p, VisionCalibrationSettings settings, bool holdoutOnly)
    {
        float split = run.Observations[0].CaptureTimestamp + settings.fitDurationSec;
        var sb = new StringBuilder();
        sb.AppendLine($"  {(holdoutOnly ? "holdout" : "all")}, gate-passing, by BLE angle: n | raw MAE/bias -> corrected MAE/bias" +
                      (p.accepted ? "" : " (profile not accepted: corrected = what it WOULD give)"));
        double rawAll = 0, corAll = 0; int nAll = 0;
        for (float lo = -140f; lo < 0f; lo += 20f)
        {
            double rawSum = 0, rawBias = 0, corSum = 0, corBias = 0; int n = 0;
            for (int i = 0; i < run.Observations.Length; i++)
            {
                VisionCalibrationObservation o = run.Observations[i];
                if (holdoutOnly && o.CaptureTimestamp < split) continue;
                if (!o.PassedEstimatorGates || float.IsNaN(run.BleAtCapture[i])) continue;
                float ble = run.BleAtCapture[i];
                if (ble < lo || ble >= lo + 20f && !(lo + 20f >= 0f && ble <= 5f)) continue;
                float raw = o.RawAngleDeg - ble;
                float cor = Correct(p, o.RawAngleDeg) - ble;
                rawSum += Math.Abs(raw); rawBias += raw; corSum += Math.Abs(cor); corBias += cor; n++;
            }
            if (n == 0) continue;
            rawAll += rawSum; corAll += corSum; nAll += n;
            sb.AppendLine($"    {lo,5:F0}..{lo + 20f,-4:F0} n={n,4} | {rawSum / n,5:F1} / {rawBias / n,+6:F1} -> {corSum / n,5:F1} / {corBias / n,+6:F1}");
        }
        if (nAll > 0) sb.AppendLine($"    all         n={nAll,4} | MAE {rawAll / nAll:F2} -> {corAll / nAll:F2}");
        return sb.ToString();
    }

    /// <summary>The correction a profile applies, whether or not it was accepted.</summary>
    public static float Correct(VisionCalibrationProfile p, float raw)
        => VisionAngleCorrection.Apply(raw, p.gain, p.bias,
            p.curve_applied || (p.curve_knots_raw_deg != null && p.curve_knots_raw_deg.Length >= 2
                && p.curve_holdout_median_abs < p.affine_holdout_median_abs)
                ? p.curve_knots_raw_deg : null, p.curve_correction_deg);

    public static Run Load(string path)
    {
        string[] lines = File.ReadAllLines(path);
        int headerLine = 0;
        string verdict = "";
        while (headerLine < lines.Length && lines[headerLine].StartsWith("#", StringComparison.Ordinal))
        {
            verdict += lines[headerLine].TrimStart('#', ' ');
            headerLine++;
        }
        string[] header = lines[headerLine].Split(',');
        var col = new Dictionary<string, int>(StringComparer.Ordinal);
        for (int i = 0; i < header.Length; i++) col[header[i].Trim()] = i;

        var observations = new List<VisionCalibrationObservation>();
        var bleAtCapture = new List<float>();
        var packets = new SortedDictionary<long, (double sumRaw, double sumUnc, double sumCla, int n, bool clamped)>();
        for (int li = headerLine + 1; li < lines.Length; li++)
        {
            if (string.IsNullOrWhiteSpace(lines[li])) continue;
            string[] c = lines[li].Split(',');
            float F(string name) => col.TryGetValue(name, out int k) && k < c.Length ? ParseFloat(c[k]) : float.NaN;
            string S(string name) => col.TryGetValue(name, out int k) && k < c.Length ? c[k].Trim() : "";

            var o = new VisionCalibrationObservation
            {
                CaptureTimestamp = F("capture_t"),
                EmitTimestamp = F("emit_t"),
                RawAngleDeg = F("raw_model_angle_deg"),
                // Legacy emitted_angle_deg duplicated the hypothetical corrected value.
                // Only the explicitly named new column proves an actual output was recorded.
                EmittedAngleDeg = F("actual_emitted_angle_deg"),
                RawConfidence = F("raw_conf"),
                ScaledConfidence = F("scaled_conf"),
                KeypointDisagreementPx = F("kp_disagreement_px"),
                TipConfidence = F("tip_conf"),
                MidConfidence = F("mid_conf"),
                HingeConfidence = F("hinge_conf"),
                Source = Enum.TryParse(S("source"), out HingeObservationSource src) ? src : HingeObservationSource.DirectModel,
                RejectReason = Enum.TryParse(S("reject_reason"), out HingeAngleEstimator.RejectReason rr) ? rr : HingeAngleEstimator.RejectReason.None,
                PassedEstimatorGates = S("passed_estimator_gates") == "1",
                WasClamped = S("was_clamped") == "1",
                CropRect = new RectInt((int)F("crop_x"), (int)F("crop_y"), (int)F("crop_w"), (int)F("crop_h")),
                Trust = (FrameTrust)(int)F("trust_bits"),
                // Columns added 11/09; older files leave them unset.
                ModelAngleSigmaDeg = col.ContainsKey("angle_sigma_deg") ? F("angle_sigma_deg") : 0f,
                KeypointPresence = col.ContainsKey("presence_tip")
                    ? new Vector3(F("presence_tip"), F("presence_mid"), F("presence_hinge"))
                    : new Vector3(float.NaN, float.NaN, float.NaN),
            };
            observations.Add(o);

            float tUsed = F("ble_t_used"), gapPrev = F("gap_prev_ms") * 0.001f, gapNext = F("gap_next_ms") * 0.001f;
            float rate = F("ble_rate_deg_s");
            float unc = F("ble_model_unclamped_deg"), cla = F("ble_model_clamped_deg"), raw = F("ble_raw_deg");
            bleAtCapture.Add(col.ContainsKey("ble_model_at_capture_deg") ? F("ble_model_at_capture_deg") : unc);
            if (float.IsNaN(tUsed) || float.IsNaN(unc) || float.IsNaN(gapPrev) || float.IsNaN(gapNext)) continue;
            if (float.IsNaN(rate)) rate = 0f;
            // The raw sensor value is diagnostic only in the solver, so it is not rebuilt.
            bool clamped = S("ble_clamped") == "1";
            AddPacket(packets, tUsed - gapPrev, raw, unc - rate * gapPrev, Mathf.Clamp(unc - rate * gapPrev, -140f, 0f), clamped);
            AddPacket(packets, tUsed + gapNext, raw, unc + rate * gapNext, Mathf.Clamp(unc + rate * gapNext, -140f, 0f), clamped);
        }

        var ble = new List<VisionBleSample>(packets.Count);
        foreach (var kv in packets)
        {
            var v = kv.Value;
            float unc = (float)(v.sumUnc / v.n);
            ble.Add(new VisionBleSample
            {
                Timestamp = kv.Key * 1e-4f,
                RawDeg = (float)(v.sumRaw / v.n),
                ModelUnclampedDeg = unc,
                ModelClampedDeg = (float)(v.sumCla / v.n),
                WasClamped = v.clamped,
            });
        }
        return new Run
        {
            Path = path,
            Observations = observations.ToArray(),
            Ble = ble.ToArray(),
            BleAtCapture = bleAtCapture.ToArray(),
            RecordedVerdict = verdict.Length > 260 ? verdict.Substring(0, 260) : verdict,
        };
    }

    private static void AddPacket(SortedDictionary<long, (double, double, double, int, bool)> packets,
        float t, float raw, float unc, float cla, bool clamped)
    {
        // Two observations that share a bracketing packet rebuild it at the same time
        // (to 0.1 ms) with slightly different values; average them.
        long key = (long)Math.Round(t * 1e4);
        if (packets.TryGetValue(key, out var e))
            packets[key] = (e.Item1 + raw, e.Item2 + unc, e.Item3 + cla, e.Item4 + 1, e.Item5 || clamped);
        else
            packets[key] = (raw, unc, cla, 1, clamped);
    }

    private static float ParseFloat(string s)
        => float.TryParse(s, NumberStyles.Float, CultureInfo.InvariantCulture, out float v) ? v : float.NaN;
}
