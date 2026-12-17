using System;
using System.Collections.Generic;
using System.IO;
using System.Text;
using UnityEditor;
using UnityEngine;

/// <summary>
/// Offline check of <see cref="BleHingeKalman"/> against synthetic hinge trajectories
/// (constant velocity, accelerating, decelerating, sudden stop, reversal, sinusoid, exam
/// sweep). Samples are 18 Hz with +-5 ms timing jitter (the filter is fed the NOMINAL
/// time, i.e. jitter is unmodelled timing error) and 0.5 deg Gaussian noise. At 72 Hz frame
/// times the hinge at (frame time + horizon) is estimated three ways: hold the last sample,
/// constant-velocity extrapolation (TrackedCropPolicy.UpdateRate, tau 0.1 s), and the Kalman
/// predictor. Coverage is the share of frames whose truth lies inside
/// centre +- max(minHalf, K*sigma), which is what the tracked-crop window relies on.
/// Writes Logs/BlePredictorSelfTest.txt. Run from the menu or: BleHingePredictorSelfTest.Run();
/// </summary>
public static class BleHingePredictorSelfTest
{
    private const float MinHalf = 10f, SigmaK = 3f;
    private const float SampleHz = 18f, FrameHz = 72f, JitterSec = 0.005f, NoiseDeg = 0.5f;
    private static readonly float[] HorizonsMs = { 0f, 30f, 60f, 100f };
    private static readonly int[] Seeds = { 11, 22, 33, 44, 55 };

    public static bool Passed { get; private set; }

    private struct Scenario
    {
        public string Name;
        public float Duration;
        public Func<float, float> Truth;
    }

    private static float Clamp(float v) => Mathf.Clamp(v, -140f, 0f);

    private static float MinJerk(float tau)
    {
        tau = Mathf.Clamp01(tau);
        return 10f * tau * tau * tau - 15f * tau * tau * tau * tau + 6f * tau * tau * tau * tau * tau;
    }

    private static Scenario[] Scenarios() => new[]
    {
        new Scenario { Name = "cv60", Duration = 1.5f, Truth = t => Clamp(-135f + 60f * t) },
        new Scenario { Name = "cv150", Duration = 0.9f, Truth = t => Clamp(-138f + 150f * t) },
        new Scenario { Name = "accel300", Duration = 0.95f, Truth = t => Clamp(-140f + 0.5f * 300f * t * t) },
        new Scenario { Name = "decel", Duration = 1.6f, Truth = t =>
        {
            float ts = Mathf.Min(t, 0.8f);
            return Clamp(-120f + 240f * ts - 150f * ts * ts);
        } },
        new Scenario { Name = "suddenStop", Duration = 1.6f, Truth = t => Clamp(-130f + 150f * Mathf.Min(t, 0.6f)) },
        new Scenario { Name = "reversal", Duration = 3f, Truth = t =>
        {
            float ph = t % 1f;                       // 0.5 s up at 120 deg/s, 0.5 s down
            return Clamp(-100f + 120f * (ph < 0.5f ? ph : 1f - ph));
        } },
        new Scenario { Name = "sine1Hz", Duration = 3f, Truth = t => Clamp(-70f + 50f * Mathf.Sin(2f * Mathf.PI * t)) },
        new Scenario { Name = "examSweep", Duration = 2.2f, Truth = t =>
        {
            // 0.3 s rest at extension (0), 0.8 s to full flexion (-140), 0.8 s back, 0.3 s rest.
            if (t < 0.3f) return 0f;
            if (t < 1.1f) return Clamp(-140f * MinJerk((t - 0.3f) / 0.8f));
            if (t < 1.9f) return Clamp(-140f * (1f - MinJerk((t - 1.1f) / 0.8f)));
            return 0f;
        } },
    };

    private sealed class Stat
    {
        public readonly List<float> Err = new List<float>();
        public int Inside, Total;
        public float Mae() { float s = 0; foreach (var e in Err) s += e; return Err.Count > 0 ? s / Err.Count : 0f; }
        public float P95()
        {
            if (Err.Count == 0) return 0f;
            var a = Err.ToArray(); Array.Sort(a);
            return a[Mathf.Min(a.Length - 1, (int)(0.95f * a.Length))];
        }
        public float Cov() => Total > 0 ? 100f * Inside / Total : 0f;
    }

    private static float Gauss(System.Random r)
    {
        double u1 = 1.0 - r.NextDouble(), u2 = r.NextDouble();
        return (float)(Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2));
    }

    // [scenario][horizon] -> hold, cv, kf
    private static void Evaluate(float tau, float sigmaAcc, Scenario sc, Stat[] hold, Stat[] cv, Stat[] kf)
    {
        foreach (int seed in Seeds)
        {
            var rng = new System.Random(seed);
            var kfi = new BleHingeKalman { AccelTauSec = tau, SigmaAccelDegPerSec2 = sigmaAcc, MeasNoiseDeg = NoiseDeg };
            double dtS = 1.0 / SampleHz, dtF = 1.0 / FrameHz;
            double phase = rng.NextDouble() * dtS;
            double nextSample = phase;
            int samples = 0;
            float lastVal = 0f, lastAngle = 0f, rate = 0f; double lastT = 0;
            for (double tf = 0; tf < sc.Duration; tf += dtF)
            {
                while (nextSample <= tf)
                {
                    float tt = (float)(nextSample + (rng.NextDouble() * 2 - 1) * JitterSec);
                    float meas = sc.Truth(Mathf.Clamp(tt, 0f, sc.Duration)) + NoiseDeg * Gauss(rng);
                    kfi.AddSample(nextSample, meas);
                    if (samples > 0) rate = TrackedCropPolicy.UpdateRate(rate, lastAngle, meas, (float)(nextSample - lastT), 0.1f);
                    lastAngle = meas; lastT = nextSample; lastVal = meas;
                    samples++;
                    nextSample += dtS;
                }
                if (samples < 3) continue;
                for (int h = 0; h < HorizonsMs.Length; h++)
                {
                    double te = tf + HorizonsMs[h] / 1000.0;
                    float truth = sc.Truth(Mathf.Clamp((float)te, 0f, sc.Duration));
                    hold[h].Err.Add(Mathf.Abs(lastVal - truth));
                    float cvPred = Clamp(lastAngle + rate * (float)(te - lastT));
                    cv[h].Err.Add(Mathf.Abs(cvPred - truth));
                    if (kfi.TryPredict(te, out float a, out _, out float sg))
                    {
                        kf[h].Err.Add(Mathf.Abs(a - truth));
                        kf[h].Total++;
                        if (Mathf.Abs(a - truth) <= Mathf.Max(MinHalf, SigmaK * sg)) kf[h].Inside++;
                    }
                    else { kf[h].Err.Add(Mathf.Abs(lastVal - truth)); kf[h].Total++; }
                }
            }
        }
    }

    private static Stat[] NewStats() { var s = new Stat[HorizonsMs.Length]; for (int i = 0; i < s.Length; i++) s[i] = new Stat(); return s; }

    [MenuItem("MR Trainer/Run BLE Hinge Predictor Self-Test")]
    public static void Run() => Execute();

    public static bool Execute()
    {
        var proto = new BleHingeKalman();
        float tau = proto.AccelTauSec, sg = proto.SigmaAccelDegPerSec2;
        var sb = new StringBuilder();
        var fails = new List<string>();
        sb.AppendLine($"BLE hinge predictor self-test  tau={tau}s sigmaAcc={sg} meas={proto.MeasNoiseDeg}deg maxHorizon={proto.MaxHorizonSec}s");
        sb.AppendLine($"18 Hz samples, +-{JitterSec * 1000:F0} ms jitter (unmodelled), {NoiseDeg} deg noise, 72 Hz frames, {Seeds.Length} seeds. Cells: MAE/p95 deg.");
        sb.AppendLine("scenario      h(ms)   hold          cv-extrap     kalman        cov%(c+-max(10,3sigma))");

        foreach (var sc in Scenarios())
        {
            var hold = NewStats(); var cv = NewStats(); var kf = NewStats();
            Evaluate(tau, sg, sc, hold, cv, kf);
            for (int h = 0; h < HorizonsMs.Length; h++)
            {
                sb.AppendLine($"{sc.Name,-13} {HorizonsMs[h],4:F0}   {hold[h].Mae(),5:F2}/{hold[h].P95(),5:F1}  {cv[h].Mae(),5:F2}/{cv[h].P95(),5:F1}  {kf[h].Mae(),5:F2}/{kf[h].P95(),5:F1}  {kf[h].Cov(),6:F1}");
                if ((HorizonsMs[h] == 30f || HorizonsMs[h] == 60f) && kf[h].Mae() > hold[h].Mae() + 0.05f)
                    fails.Add($"{sc.Name} +{HorizonsMs[h]:F0}ms MAE kalman {kf[h].Mae():F2} > hold {hold[h].Mae():F2}");
                if (kf[h].Cov() < 95f)
                    fails.Add($"{sc.Name} +{HorizonsMs[h]:F0}ms coverage {kf[h].Cov():F1}% < 95%");
            }
        }

        // TrackedCropPolicy.HingeWindowFromPrediction
        var range = new Vector2(-140f, 0f);
        CheckWindow(fails, "still at extension limit", TrackedCropPolicy.HingeWindowFromPrediction(-135f, 0f, 0f, 10f, 3f, 0.03f, range), -140f, -120f);
        CheckWindow(fails, "min half dominates", TrackedCropPolicy.HingeWindowFromPrediction(-70f, 2f, 100f, 10f, 3f, 0.03f, range), -80f, -60f);
        CheckWindow(fails, "sigma dominates", TrackedCropPolicy.HingeWindowFromPrediction(-70f, 5f, 100f, 10f, 3f, 0.03f, range), -88f, -52f);
        CheckWindow(fails, "centre above range", TrackedCropPolicy.HingeWindowFromPrediction(20f, 0f, 0f, 10f, 3f, 0.03f, range), -20f, 0f);
        CheckWindow(fails, "centre below range", TrackedCropPolicy.HingeWindowFromPrediction(-200f, 0f, 0f, 10f, 3f, 0.03f, range), -140f, -120f);

        // Filter behaviour: resets, ordering, horizon cap, limit clamp.
        var k = new BleHingeKalman();
        if (k.TryPredict(0, out _, out _, out _)) fails.Add("predicts with no samples");
        k.AddSample(1.0, -50f); k.AddSample(1.055, -50f); k.AddSample(1.11, -50f);
        k.AddSample(1.0, 999f);   // out of order, ignored
        if (!k.TryPredict(1.14, out float a0, out float r0, out _) || Mathf.Abs(a0 + 50f) > 1f || Mathf.Abs(r0) > 15f)
            fails.Add($"static arm predicted {a0:F2} deg, {r0:F1} deg/s");
        if (k.TryPredict(1.11 + k.MaxHorizonSec + 0.01, out _, out _, out _)) fails.Add("prediction beyond maxHorizon not refused");
        k.AddSample(2.0, -10f); // gap > resetGap: restart
        if (k.Resets != 1) fails.Add("gap did not reset the filter");
        var lim = new BleHingeKalman();
        for (int i = 0; i < 8; i++) lim.AddSample(i / 18.0, -100f - 40f * i / 18f * 3f); // plunging past -140
        if (lim.TryPredict(7 / 18.0 + 0.1, out float la, out float lr, out _) && (la < -140.001f || lr < 0f))
            fails.Add($"limit clamp failed: {la:F1} deg {lr:F1} deg/s");

        bool pass = fails.Count == 0;
        sb.AppendLine(pass ? "RESULT: PASS" : "RESULT: FAIL");
        foreach (var f in fails) sb.AppendLine("  FAIL: " + f);
        string text = sb.ToString();
        Debug.Log("[BleHingePredictorSelfTest]\n" + text);
        try
        {
            string dir = Path.Combine(Directory.GetParent(Application.dataPath).FullName, "Logs");
            Directory.CreateDirectory(dir);
            File.WriteAllText(Path.Combine(dir, "BlePredictorSelfTest.txt"), text);
        }
        catch (Exception e) { Debug.LogWarning("[BleHingePredictorSelfTest] could not write log: " + e.Message); }
        Passed = pass;
        return pass;
    }

    private static void CheckWindow(List<string> fails, string name, Vector2 got, float min, float max)
    {
        if (Mathf.Abs(got.x - min) > 0.01f || Mathf.Abs(got.y - max) > 0.01f)
            fails.Add($"HingeWindowFromPrediction[{name}] = ({got.x:F2},{got.y:F2}) expected ({min},{max})");
    }

    /// <summary>Parameter grid for tuning: mean MAE at +30/+60 ms, worst coverage, failure count.</summary>
    public static string Sweep()
    {
        var sb = new StringBuilder("tau   sigma   meanMAE30  meanMAE60  holdMAE30  holdMAE60  worstCov  MAEfails\n");
        foreach (float tau in new[] { 0.1f, 0.2f, 0.4f })
            foreach (float sg in new[] { 200f, 400f, 600f, 1000f, 1500f, 2500f })
            {
                float m30 = 0, m60 = 0, h30 = 0, h60 = 0, worst = 100; int bad = 0, n = 0;
                foreach (var sc in Scenarios())
                {
                    var hold = NewStats(); var cv = NewStats(); var kf = NewStats();
                    Evaluate(tau, sg, sc, hold, cv, kf);
                    m30 += kf[1].Mae(); m60 += kf[2].Mae(); h30 += hold[1].Mae(); h60 += hold[2].Mae(); n++;
                    for (int h = 0; h < HorizonsMs.Length; h++) worst = Mathf.Min(worst, kf[h].Cov());
                    if (kf[1].Mae() > hold[1].Mae() + 0.05f) bad++;
                    if (kf[2].Mae() > hold[2].Mae() + 0.05f) bad++;
                }
                sb.AppendLine($"{tau:F2}  {sg,5:F0}   {m30 / n,6:F2}     {m60 / n,6:F2}     {h30 / n,6:F2}     {h60 / n,6:F2}     {worst,5:F1}     {bad}");
            }
        string s = sb.ToString();
        Debug.Log("[BleHingePredictorSelfTest.Sweep]\n" + s);
        return s;
    }
}
