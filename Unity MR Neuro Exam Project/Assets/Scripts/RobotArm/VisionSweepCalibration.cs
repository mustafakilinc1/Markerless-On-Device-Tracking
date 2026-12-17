using System;
using UnityEngine;

/// <summary>
/// Storage + application of the vision-referenced BLE sweep calibration (see VisionSweepCalibrator).
/// Single source of truth for the mapping it produces:
///   telemetry.angleMultiplier / angleOffset  (raw -> model, nudge added on top by BleAngleMapping)
///   telemetry.minAngleLimit / maxAngleLimit  (= the vision range; every hinge consumer clamps to these)
///
/// Load priority (same as LimbCalibrationStore): device PlayerPrefs (MRTrainer.VisionSweep.&lt;arm|leg&gt;.*)
/// &gt; persistentDataPath/calibration/&lt;limb&gt;.json &gt; baked Resources/Calibration/&lt;limb&gt;.json.
/// PlayerPrefs Saved: 1 = a sweep calibration is saved, -1 = explicitly cleared (hides a JSON/baked one), absent = fall through.
/// </summary>
public static class VisionSweepCalibration
{
    public struct Stored
    {
        public float multiplier, offset, nudgeDeg, visionMin, visionMax;
        public float vision1, vision2, raw1, raw2;
        public int sweepCount;
        public float residualMedian, residualP95, lagMs;
        public string savedUtc;
        public string source;   // "device" | "persistentDataPath" | "baked"
    }

    private static string K(Limb limb, string name) => $"MRTrainer.VisionSweep.{LimbCalibrationStore.Name(limb)}.{name}";

    public static bool TryLoad(Limb limb, out Stored s)
    {
        s = default;
        int saved = PlayerPrefs.GetInt(K(limb, "Saved"), 0);
        if (saved == 1)
        {
            s = new Stored
            {
                multiplier = PlayerPrefs.GetFloat(K(limb, "Mult")), offset = PlayerPrefs.GetFloat(K(limb, "Offset")),
                nudgeDeg = PlayerPrefs.GetFloat(K(limb, "Nudge")),
                visionMin = PlayerPrefs.GetFloat(K(limb, "VisMin")), visionMax = PlayerPrefs.GetFloat(K(limb, "VisMax")),
                vision1 = PlayerPrefs.GetFloat(K(limb, "Vis1")), vision2 = PlayerPrefs.GetFloat(K(limb, "Vis2")),
                raw1 = PlayerPrefs.GetFloat(K(limb, "Raw1")), raw2 = PlayerPrefs.GetFloat(K(limb, "Raw2")),
                sweepCount = PlayerPrefs.GetInt(K(limb, "Count")),
                residualMedian = PlayerPrefs.GetFloat(K(limb, "ResMed")), residualP95 = PlayerPrefs.GetFloat(K(limb, "ResP95")),
                lagMs = PlayerPrefs.GetFloat(K(limb, "LagMs")), savedUtc = PlayerPrefs.GetString(K(limb, "At")),
                source = "device",
            };
            return true;
        }
        if (saved == -1) return false;
        var d = LimbCalibrationStore.Load(limb);
        if (d == null || !d.hasVisionSweep) return false;
        s = new Stored
        {
            multiplier = d.sweepBleMultiplier, offset = d.sweepBleOffset, nudgeDeg = d.sweepNudgeDeg,
            visionMin = d.sweepVisionMinDeg, visionMax = d.sweepVisionMaxDeg,
            vision1 = d.sweepVision1Deg, vision2 = d.sweepVision2Deg, raw1 = d.sweepRaw1Deg, raw2 = d.sweepRaw2Deg,
            sweepCount = d.sweepCount, residualMedian = d.sweepResidualMedianDeg, residualP95 = d.sweepResidualP95Deg,
            lagMs = d.sweepLagMs, savedUtc = d.sweepSavedUtc, source = d.source,
        };
        return true;
    }

    public static bool Has(Limb limb) => TryLoad(limb, out _);

    /// <summary>Called by LimbCalibrationStore.Capture so the limb JSON carries the sweep block.</summary>
    public static void FillData(Limb limb, LimbCalibrationStore.Data d)
    {
        if (!TryLoad(limb, out var s)) return;
        d.hasVisionSweep = true;
        d.sweepBleMultiplier = s.multiplier; d.sweepBleOffset = s.offset; d.sweepNudgeDeg = s.nudgeDeg;
        d.sweepVisionMinDeg = s.visionMin; d.sweepVisionMaxDeg = s.visionMax;
        d.sweepVision1Deg = s.vision1; d.sweepVision2Deg = s.vision2; d.sweepRaw1Deg = s.raw1; d.sweepRaw2Deg = s.raw2;
        d.sweepCount = s.sweepCount; d.sweepResidualMedianDeg = s.residualMedian; d.sweepResidualP95Deg = s.residualP95;
        d.sweepLagMs = s.lagMs; d.sweepSavedUtc = s.savedUtc;
    }

    /// <summary>PlayerPrefs + the limb JSON. The stored offset is the telemetry angleOffset (nudge excluded).</summary>
    public static void Save(Limb limb, in Stored s)
    {
        PlayerPrefs.SetFloat(K(limb, "Mult"), s.multiplier); PlayerPrefs.SetFloat(K(limb, "Offset"), s.offset);
        PlayerPrefs.SetFloat(K(limb, "Nudge"), s.nudgeDeg);
        PlayerPrefs.SetFloat(K(limb, "VisMin"), s.visionMin); PlayerPrefs.SetFloat(K(limb, "VisMax"), s.visionMax);
        PlayerPrefs.SetFloat(K(limb, "Vis1"), s.vision1); PlayerPrefs.SetFloat(K(limb, "Vis2"), s.vision2);
        PlayerPrefs.SetFloat(K(limb, "Raw1"), s.raw1); PlayerPrefs.SetFloat(K(limb, "Raw2"), s.raw2);
        PlayerPrefs.SetInt(K(limb, "Count"), s.sweepCount);
        PlayerPrefs.SetFloat(K(limb, "ResMed"), s.residualMedian); PlayerPrefs.SetFloat(K(limb, "ResP95"), s.residualP95);
        PlayerPrefs.SetFloat(K(limb, "LagMs"), s.lagMs); PlayerPrefs.SetString(K(limb, "At"), s.savedUtc ?? "");
        PlayerPrefs.SetInt(K(limb, "Saved"), 1);
        PlayerPrefs.Save();
        LimbCalibrationStore.Save(limb, "vision sweep");
    }

    /// <summary>Forgets the sweep calibration of one limb (an explicit -1 so a baked/JSON one does not return).</summary>
    public static void Clear(Limb limb, string reason)
    {
        if (!Has(limb)) return;
        PlayerPrefs.SetInt(K(limb, "Saved"), -1);
        PlayerPrefs.Save();
        LimbCalibrationStore.Save(limb, "vision sweep cleared");
        Debug.Log($"[VisionSweep] Cleared {LimbCalibrationStore.Name(limb)} sweep calibration ({reason}).");
    }

    /// <summary>Applies the stored mapping + range to the limb's telemetry. Idempotent; false when none stored.</summary>
    public static bool TryApply(Limb limb, TelemetrySplatAvatarController tel)
    {
        if (tel == null || !TryLoad(limb, out var s)) return false;
        Apply(s, tel);
        Debug.Log($"[VisionSweep] Applied {s.source} {LimbCalibrationStore.Name(limb)} sweep calibration: mult={s.multiplier:F4} " +
                  $"offset={s.offset:F2} range=[{s.visionMin:F1},{s.visionMax:F1}] (saved {s.savedUtc}).");
        return true;
    }

    public static void Apply(in Stored s, TelemetrySplatAvatarController tel)
    {
        tel.angleMultiplier = s.multiplier;
        tel.angleOffset = s.offset;
        tel.minAngleLimit = Mathf.Min(s.visionMin, s.visionMax);
        tel.maxAngleLimit = Mathf.Max(s.visionMin, s.visionMax);
        SyncEstimator(tel);
    }

    public static void SyncEstimator(TelemetrySplatAvatarController tel)
    {
        if (tel != TelemetrySplatAvatarController.Active) return;   // the estimator follows the active limb only
        var est = UnityEngine.Object.FindFirstObjectByType<HingeAngleEstimator>();
        if (est != null) est.SyncPhysicalRange();
    }
}
