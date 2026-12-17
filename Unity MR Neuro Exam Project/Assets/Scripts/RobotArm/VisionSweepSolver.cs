using System;
using System.Collections.Generic;
using UnityEngine;

/// <summary>
/// Pure fit for the vision-referenced BLE sweep calibration (no scene dependencies, only Mathf).
/// Vision endpoints define the limb's range; the BLE raw->model mapping is scaled and shifted so the
/// raw range lands exactly on that vision range, then verified against the slow sweeps.
/// </summary>
public static class VisionSweepSolver
{
    public struct Sample
    {
        public float t, v;
        public Sample(float t, float v) { this.t = t; this.v = v; }
    }

    public const float MinBleSpanDeg = 20f;          // BLE must move at least this much during the sweeps
    public const float MinAbsCorrelation = 0.6f;     // BLE vs vision during the sweeps (direction check only)
    public const float MaxLagSeconds = 0.5f;
    public const float LagStepSeconds = 0.02f;
    public const float MinAbsMultiplier = 0.3f, MaxAbsMultiplier = 3f;   // sanity only
    public const int FilterWindow = 5;               // running median applied to BLE before taking extremes

    public struct Input
    {
        public float vision1, vision2;               // vision-only stops (hold medians), either order
        public List<Sample> rawSweep;                // raw BLE during the sweeps (any rate)
        public List<Sample> visionSweep;             // vision angle during the sweeps
    }

    public struct Result
    {
        public bool ok;
        public string reason;
        public float multiplier;       // model = multiplier * raw + offset
        public float offset;           // total offset (the nudge is NOT included)
        public float rawA, rawB;       // BLE low / high stop (robust extremes over the sweeps)
        public float vision1, vision2;
        public float visionMin, visionMax;
        public float correlation, lagSeconds;
        public float residualMedian, residualP95;   // informational only, never gates
        public int pairedSamples, bleLowVisits, bleHighVisits;
    }

    /// <summary>
    /// Spec: vision gives the joint's min/max (hold medians); BLE's min/max over the sweeps are mapped linearly onto
    /// them. Direction (BLE_min -> vision min or max) comes from the sign of the BLE/vision correlation during the
    /// sweeps. Residuals are reported but do not gate (vision lags and under-reads fast motion).
    /// </summary>
    public static Result Solve(in Input input)
    {
        var r = new Result { vision1 = input.vision1, vision2 = input.vision2 };
        r.visionMin = Mathf.Min(input.vision1, input.vision2);
        r.visionMax = Mathf.Max(input.vision1, input.vision2);
        var raw = input.rawSweep; var vis = input.visionSweep;
        if (raw == null || raw.Count < 30) { r.reason = "no BLE data during sweeps"; return r; }
        if (vis == null || vis.Count < 10) { r.reason = "no vision data during sweeps"; return r; }

        float[] f = MedianFilter(raw);
        float lo = float.MaxValue, hi = float.MinValue;
        for (int i = 0; i < f.Length; i++) { lo = Mathf.Min(lo, f[i]); hi = Mathf.Max(hi, f[i]); }
        if (hi - lo < MinBleSpanDeg) { r.reason = $"BLE only moved {hi - lo:F0} deg during the sweeps"; return r; }

        // Per-visit extremes: a visit is a stay beyond 25% / 75% of the BLE span. Median across visits per side.
        float span = hi - lo, tLo = lo + 0.25f * span, tHi = hi - 0.25f * span;
        var lows = new List<float>(); var highs = new List<float>();
        int zone = 0; float ext = 0f;
        for (int i = 0; i < f.Length; i++)
        {
            int z = f[i] <= tLo ? -1 : (f[i] >= tHi ? 1 : 0);
            if (z == 0) continue;
            if (z != zone)
            {
                if (zone == -1) lows.Add(ext); else if (zone == 1) highs.Add(ext);
                zone = z; ext = f[i];
            }
            else ext = z < 0 ? Mathf.Min(ext, f[i]) : Mathf.Max(ext, f[i]);
        }
        if (zone == -1) lows.Add(ext); else if (zone == 1) highs.Add(ext);
        r.bleLowVisits = lows.Count; r.bleHighVisits = highs.Count;
        if (lows.Count == 0 || highs.Count == 0) { r.reason = "BLE did not reach both stops"; return r; }
        float bleMin = Median(lows), bleMax = Median(highs);
        if (bleMax - bleMin < MinBleSpanDeg) { r.reason = "BLE stops too close together"; return r; }

        // Direction from correlation at the best lag.
        float bestC = 0f, bestLag = 0f; int bestN = 0;
        int steps = Mathf.RoundToInt(MaxLagSeconds / LagStepSeconds);
        var fs = new List<Sample>(raw.Count);
        for (int i = 0; i < raw.Count; i++) fs.Add(new Sample(raw[i].t, f[i]));
        for (int li = -steps; li <= steps; li++)
        {
            float lag = li * LagStepSeconds;
            float c = Correlation(fs, vis, lag, out int n);
            if (n >= 20 && Mathf.Abs(c) > Mathf.Abs(bestC)) { bestC = c; bestLag = lag; bestN = n; }
        }
        r.correlation = bestC; r.lagSeconds = bestLag; r.pairedSamples = bestN;
        if (bestN < 20) { r.reason = "no overlapping BLE/vision samples"; return r; }
        if (Mathf.Abs(bestC) < MinAbsCorrelation) { r.reason = $"BLE and vision barely correlate ({bestC:F2})"; return r; }

        float vAtBleMin = bestC > 0f ? r.visionMin : r.visionMax;
        float vAtBleMax = bestC > 0f ? r.visionMax : r.visionMin;
        r.rawA = bleMin; r.rawB = bleMax;
        r.multiplier = (vAtBleMax - vAtBleMin) / (bleMax - bleMin);
        r.offset = vAtBleMin - r.multiplier * bleMin;
        if (float.IsNaN(r.multiplier) || Mathf.Abs(r.multiplier) < MinAbsMultiplier || Mathf.Abs(r.multiplier) > MaxAbsMultiplier)
        { r.reason = $"scale {r.multiplier:F2} implausible (vision range {r.visionMax - r.visionMin:F0} deg vs BLE {bleMax - bleMin:F0} deg)"; return r; }

        // Informational residual at the best lag.
        var errs = new List<float>(vis.Count);
        int idx = 0; float t0 = raw[0].t, t1 = raw[raw.Count - 1].t;
        for (int i = 0; i < vis.Count; i++)
        {
            float t = vis[i].t - bestLag;
            if (t < t0 || t > t1) continue;
            errs.Add(Mathf.Abs(r.multiplier * Interp(fs, t, ref idx) + r.offset - vis[i].v));
        }
        if (errs.Count > 0) { errs.Sort(); r.residualMedian = Percentile(errs, 0.5f); r.residualP95 = Percentile(errs, 0.95f); }
        r.ok = true;
        return r;
    }

    /// <summary>Running median of FilterWindow (spike rejection, cheap at any sample rate).</summary>
    public static float[] MedianFilter(List<Sample> s)
    {
        int n = s.Count; var o = new float[n]; var w = new float[FilterWindow];
        for (int i = 0; i < n; i++)
        {
            int c = 0;
            for (int k = Mathf.Max(0, i - FilterWindow / 2); k <= Mathf.Min(n - 1, i + FilterWindow / 2); k++) w[c++] = s[k].v;
            Array.Sort(w, 0, c);
            o[i] = w[c / 2];
        }
        return o;
    }

    private static float Correlation(List<Sample> raw, List<Sample> vis, float lag, out int n)
    {
        double sx = 0, sy = 0, sxx = 0, syy = 0, sxy = 0; n = 0;
        float t0 = raw[0].t, t1 = raw[raw.Count - 1].t; int idx = 0;
        for (int i = 0; i < vis.Count; i++)
        {
            float t = vis[i].t - lag;
            if (t < t0 || t > t1) continue;
            double x = Interp(raw, t, ref idx), y = vis[i].v;
            sx += x; sy += y; sxx += x * x; syy += y * y; sxy += x * y; n++;
        }
        if (n < 3) return 0f;
        double cov = sxy - sx * sy / n, vx = sxx - sx * sx / n, vy = syy - sy * sy / n;
        if (vx < 1e-9 || vy < 1e-9) return 0f;
        return (float)(cov / Math.Sqrt(vx * vy));
    }

    // Linear interpolation; vis is time-ordered so idx only moves forward (reset when t jumps back).
    private static float Interp(List<Sample> s, float t, ref int idx)
    {
        if (idx >= s.Count - 1 || s[idx].t > t) idx = 0;
        while (idx < s.Count - 2 && s[idx + 1].t < t) idx++;
        Sample a = s[idx], b = s[idx + 1];
        float dt = b.t - a.t;
        if (dt < 1e-5f) return a.v;
        return Mathf.Lerp(a.v, b.v, Mathf.Clamp01((t - a.t) / dt));
    }

    public static float Percentile(List<float> sorted, float q)
    {
        if (sorted.Count == 0) return 0f;
        float pos = Mathf.Clamp01(q) * (sorted.Count - 1);
        int lo = Mathf.FloorToInt(pos), hi = Mathf.Min(lo + 1, sorted.Count - 1);
        return Mathf.Lerp(sorted[lo], sorted[hi], pos - lo);
    }

    public static float Median(List<float> unsorted)
    {
        if (unsorted.Count == 0) return float.NaN;
        var c = new List<float>(unsorted); c.Sort();
        return Percentile(c, 0.5f);
    }

    // ── Self test (Editor menu: Tools/Calibration/Vision Sweep Self-Test) ──

    /// <summary>
    /// Synthetic 3-sweep runs, BLE at 300 Hz in bursts: BLE = scale*true + offset (+ noise, spikes, lag) vs vision.
    /// Cases: positive scale, NEGATIVE scale (device-like, raw +14..140 vs model -140..0), and a flat run (rejected).
    /// </summary>
    public static string SelfTest()
    {
        var rng = new System.Random(1234);
        float Gauss() { double u1 = 1.0 - rng.NextDouble(), u2 = rng.NextDouble(); return (float)(Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2)); }
        // Joint: triangle wave between jmin and jmax, 3 s per traverse, 4 traverses (start end + 3 sweeps).
        float Truth(float t, float jmin, float jmax) { float ph = Mathf.Repeat(t / 3f, 2f); return jmax + (jmin - jmax) * (ph < 1f ? ph : 2f - ph); }
        var report = new System.Text.StringBuilder(); bool pass = true;

        void Case(string name, float jmin, float jmax, float scale, float offset, bool flat, float visHoldBias, float expMult, float expOff)
        {
            const float lagS = 0.15f;
            var inp = new Input { rawSweep = new List<Sample>(), visionSweep = new List<Sample>(),
                vision1 = jmin + visHoldBias, vision2 = jmax - visHoldBias };
            float jm = (jmin + jmax) * 0.5f;
            // BLE: ~300 Hz with jitter; vision: 30 Hz, lagging, under-reads the very ends (overshoot realism not needed).
            for (float t = 0f; t < 12f; t += 1f / 300f)
            {
                float j = flat ? jm : Truth(t - 0.0f, jmin, jmax);
                float v = scale * j + offset + 0.7f * Gauss();
                if (rng.NextDouble() < 0.002) v += 60f;       // glitch spike
                inp.rawSweep.Add(new Sample(t, v));
            }
            for (float t = 0f; t < 12f; t += 1f / 30f)
            {
                float j = flat ? jm : Truth(t - lagS, jmin, jmax);
                inp.visionSweep.Add(new Sample(t, j + 1.5f * Gauss()));
            }
            var res = Solve(inp);
            bool ok;
            if (flat) ok = !res.ok;
            else ok = res.ok && Mathf.Abs(res.multiplier - expMult) < 0.04f * Mathf.Abs(expMult) && Mathf.Abs(res.offset - expOff) < 4f;
            pass &= ok;
            report.AppendLine($"{name}: ok={res.ok} mult={res.multiplier:F3} (expect {expMult:F3}) offset={res.offset:F2} (expect {expOff:F2}) " +
                $"corr={res.correlation:F2} lag={res.lagSeconds * 1000f:F0}ms visits lo/hi={res.bleLowVisits}/{res.bleHighVisits} resid med={res.residualMedian:F1} reason='{res.reason}' -> {(ok ? "PASS" : "FAIL")}");
        }

        // BLE = 1.25*j + 7, joint 0..-120: BLE min -143 -> vision min -120, BLE max 7 -> vision 0: mult 0.8, offset -5.6.
        Case("positive scale", -120f, 0f, 1.25f, 7f, false, 0f, 0.8f, -5.6f);
        // Device-like: BLE = -1.0*j + 2 (raw +2..122 for joint 0..-120): vision min (-120) pairs with BLE max (122): mult -1.
        Case("negative scale", -120f, 0f, -1f, 2f, false, 0f, -1f, 2f);
        Case("flat (no sweeps)", -120f, 0f, 1f, 0f, true, 0f, 0f, 0f);
        report.Insert(0, pass ? "VisionSweepSolver self-test PASS\n" : "VisionSweepSolver self-test FAIL\n");
        return report.ToString();
    }
}
