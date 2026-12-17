using System;
using System.Collections.Generic;
using System.IO;
using UnityEngine;

/// <summary>
/// Per-limb calibration as JSON (one file per limb) so a headset calibration can be pulled with adb and
/// baked into the app ("permanently written").
///
///   write : Application.persistentDataPath/calibration/arm.json and leg.json
///           (adb: /sdcard/Android/data/&lt;package&gt;/files/calibration/)
///   read  : (1) PlayerPrefs saved on this device (each component's own Saved flag)  - always wins,
///           (2) the persistentDataPath file,
///           (3) the baked TextAsset Resources/Calibration/&lt;arm|leg&gt;.json.
///   This class only serves (2) and (3); components consult it when their own PlayerPrefs are absent.
///
/// NOT stored: the arm's ROOM placement (the 4 corner anchors / RobotBase display offsets). That is
/// room-specific and lives in the anchor store; baking it into the app would be wrong in any other room.
/// The leg is stored RELATIVE TO THE ARM (LegRigPlacement), which is room-independent.
/// </summary>
public static class LimbCalibrationStore
{
    public const int Schema = 1;

    [Serializable]
    public class Data
    {
        public int schema = Schema;
        public string limb;
        public string profile;
        public string savedUtc;
        public string appVersion;
        public string modelName;
        public string note = "Room placement (spatial anchors, RobotBase display offsets) is room-specific and is NOT stored here; it stays in the anchor store.";

        [Tooltip("Rig base uniform scale, metres per splat unit.")]
        public float scale;

        public bool hasBaseOffsets;
        public float baseScaleOffset;      // SplatArmOffsetController.scaleOffset (additive on the authored scale)
        public Vector3 basePosOffset;      // SplatArmOffsetController.positionOffset
        public Vector3 baseRotOffset;      // SplatArmOffsetController.rotationOffset

        public bool hasHingeOffsets;
        public Vector3 hingePosOffset;     // rig.telemetry.positionOffset
        public Vector3 hingeRotOffset;     // rig.telemetry.rotationOffset

        public bool hasLandmarks;
        public Vector3 proximalLandmark;   // arm: elbow, leg: back of heel (hinge space, splat units)
        public Vector3 distalLandmark;     // arm: wrist, leg: toe tip

        public bool hasProbeTip;
        public Vector3 probeTip;           // controller-anchor local, right controller (shared by both limbs)

        public bool hasLegRelative;        // leg only
        public Vector3 legRelPos;          // metres, in the arm base's (unscaled) rotation frame
        public Quaternion legRelRot;       // relative to the arm base rotation
        public Vector3 legRelEuler;        // informational (legRelRot)
        public float legRelScale;          // metres per splat unit

        // Vision-referenced BLE sweep calibration (VisionSweepCalibration). Missing in old files = false/0.
        public bool hasVisionSweep;
        public float sweepBleMultiplier;     // telemetry.angleMultiplier
        public float sweepBleOffset;         // telemetry.angleOffset actually set (nudge excluded)
        public float sweepNudgeDeg;          // BleManualOffsetNudgeDeg at that time (informational)
        public float sweepVisionMinDeg;      // model min/max limit = the vision range
        public float sweepVisionMaxDeg;
        public float sweepVision1Deg, sweepVision2Deg;
        public float sweepRaw1Deg, sweepRaw2Deg;
        public int sweepCount;
        public float sweepResidualMedianDeg, sweepResidualP95Deg, sweepLagMs;
        public string sweepSavedUtc;

        [NonSerialized] public string source;   // "persistentDataPath" or "baked"
    }

    public static string Name(Limb limb) => limb == Limb.Leg ? "leg" : "arm";
    public static string Dir => Path.Combine(Application.persistentDataPath, "calibration");
    public static string FilePath(Limb limb) => Path.Combine(Dir, Name(limb) + ".json");

    private static readonly Dictionary<Limb, Data> _cache = new Dictionary<Limb, Data>();
    private static readonly HashSet<Limb> _cacheMiss = new HashSet<Limb>();

    /// <summary>Priority 2 then 3 (device PlayerPrefs are the caller's job). Null when nothing exists.</summary>
    public static Data Load(Limb limb)
    {
        if (_cache.TryGetValue(limb, out var c)) return c;
        if (_cacheMiss.Contains(limb)) return null;
        Data d = null;
        try
        {
            string path = FilePath(limb);
            if (File.Exists(path))
            {
                d = JsonUtility.FromJson<Data>(File.ReadAllText(path));
                if (d != null) d.source = "persistentDataPath";
            }
        }
        catch (Exception e) { Debug.LogWarning($"[LimbCalibration] Reading {FilePath(limb)} failed: {e.Message}"); }
        if (d == null)
        {
            var ta = Resources.Load<TextAsset>("Calibration/" + Name(limb));
            if (ta != null)
            {
                try { d = JsonUtility.FromJson<Data>(ta.text); if (d != null) d.source = "baked"; }
                catch (Exception e) { Debug.LogWarning($"[LimbCalibration] Baked {Name(limb)}.json invalid: {e.Message}"); }
            }
        }
        if (d != null) { _cache[limb] = d; Debug.Log($"[LimbCalibration] Loaded {Name(limb)} calibration from {d.source} (saved {d.savedUtc}, scale {d.scale:F4})."); }
        else _cacheMiss.Add(limb);
        return d;
    }

    public static void Invalidate(Limb limb) { _cache.Remove(limb); _cacheMiss.Remove(limb); }

    // ── Capture / save ──────────────────────────────────────────

    private static LimbRig RigFor(Limb limb)
    {
        var m = LimbRigManager.Instance;
        if (m != null) return m.RigFor(limb);
        foreach (var r in UnityEngine.Object.FindObjectsByType<LimbRig>(FindObjectsInactive.Include, FindObjectsSortMode.None))
            if (r.limb == limb) return r;
        return null;
    }

    /// <summary>Snapshot of the live state of one limb (null when the limb has no rig / base).</summary>
    public static Data Capture(Limb limb)
    {
        var rig = RigFor(limb);
        Transform baseT = rig != null ? rig.Base : null;
        SplatArmOffsetController offsets = baseT != null ? baseT.GetComponent<SplatArmOffsetController>() : null;
        if (limb == Limb.Arm && offsets == null)
            offsets = UnityEngine.Object.FindFirstObjectByType<SplatArmOffsetController>();
        if (baseT == null && offsets != null && limb == Limb.Arm) baseT = offsets.transform;
        if (baseT == null) return null;

        var d = new Data
        {
            limb = Name(limb),
            profile = rig != null ? rig.calibrationProfile : "",
            savedUtc = DateTime.UtcNow.ToString("o"),
            appVersion = Application.version,
            modelName = rig != null ? rig.modelName : "",
            scale = Mathf.Abs(baseT.lossyScale.y),
        };
        if (offsets != null)
        {
            d.hasBaseOffsets = true;
            d.baseScaleOffset = offsets.scaleOffset;
            d.basePosOffset = offsets.positionOffset;
            d.baseRotOffset = offsets.rotationOffset;
        }
        var tel = rig != null ? rig.telemetry : null;
        if (tel != null)
        {
            // Public fields; there is no "saved on this device" accessor (needed from workstream B, see report).
            d.hasHingeOffsets = true;
            d.hingePosOffset = tel.positionOffset;
            d.hingeRotOffset = tel.rotationOffset;
        }
        var aligner = UnityEngine.Object.FindFirstObjectByType<ArmLandmarkAligner>();
        if (aligner != null)
        {
            d.hasProbeTip = true; d.probeTip = aligner.probeTipOffset;
            if (limb == Limb.Arm) { d.hasLandmarks = true; d.proximalLandmark = aligner.elbowLandmarkLocal; d.distalLandmark = aligner.wristLandmarkLocal; }
        }
        VisionSweepCalibration.FillData(limb, d);
        if (limb == Limb.Leg && rig != null)
        {
            d.hasLandmarks = true; d.proximalLandmark = rig.proximalLandmarkLocal; d.distalLandmark = rig.distalLandmarkLocal;
            var lp = rig.Base.GetComponent<LegRigPlacement>();
            if (lp != null && lp.HasPlacement)
            {
                d.hasLegRelative = true;
                d.legRelPos = lp.RelativePosition; d.legRelRot = lp.RelativeRotation;
                d.legRelEuler = lp.RelativeRotation.eulerAngles; d.legRelScale = lp.Scale;
                d.scale = lp.Scale;
            }
        }
        return d;
    }

    /// <summary>Writes the limb's JSON next to the app's data (adb-pullable). Returns false when it could not.</summary>
    public static bool Save(Limb limb, string reason = null)
    {
        try
        {
            var d = Capture(limb);
            if (d == null) return false;
            Directory.CreateDirectory(Dir);
            File.WriteAllText(FilePath(limb), JsonUtility.ToJson(d, true));
            Invalidate(limb);
            Debug.Log($"[LimbCalibration] Saved {Name(limb)} -> {FilePath(limb)} (scale {d.scale:F4}{(string.IsNullOrEmpty(reason) ? "" : ", " + reason)})");
            return true;
        }
        catch (Exception e) { Debug.LogWarning($"[LimbCalibration] Save {Name(limb)} failed: {e.Message}"); return false; }
    }

    /// <summary>Saves every limb that has a rig in the scene (CalibrationUIManager.SaveCalibration path).</summary>
    public static void SaveAll(string reason = null)
    {
        Save(Limb.Arm, reason);
        if (RigFor(Limb.Leg) != null) Save(Limb.Leg, reason);
    }

    // ── Startup application of hinge offsets ─────────────────────
    // SplatArmOffsetController / LegRigPlacement / ArmLandmarkAligner apply their own baked fallbacks.
    // The hinge driver belongs to another workstream, so its baked offsets are applied from here.

    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
    private static void CreateApplier()
    {
        if (UnityEngine.Object.FindFirstObjectByType<LimbRig>(FindObjectsInactive.Include) == null) return;
        if (UnityEngine.Object.FindFirstObjectByType<BakedHingeOffsetApplier>() != null) return;
        new GameObject("LimbCalibration baked hinge offsets").AddComponent<BakedHingeOffsetApplier>();
    }

    [DefaultExecutionOrder(100)]
    private sealed class BakedHingeOffsetApplier : MonoBehaviour
    {
        private void Start()
        {
            foreach (var rig in FindObjectsByType<LimbRig>(FindObjectsInactive.Include, FindObjectsSortMode.None))
            {
                var tel = rig.telemetry;
                if (tel == null) continue;
                // Heuristic "nothing device-local was loaded": both offsets are zero. (A device save of exactly
                // zero offsets would be overridden by a non-zero baked value - needs a HasSavedOffsets accessor.)
                if (tel.positionOffset != Vector3.zero || tel.rotationOffset != Vector3.zero) continue;
                var d = Load(rig.limb);
                if (d == null || !d.hasHingeOffsets) continue;
                if (d.hingePosOffset == Vector3.zero && d.hingeRotOffset == Vector3.zero) continue;
                tel.PositionOffset = d.hingePosOffset;
                tel.RotationOffset = d.hingeRotOffset;
                Debug.Log($"[LimbCalibration] Applied {d.source} hinge offsets to {rig.limb}: pos={d.hingePosOffset} rot={d.hingeRotOffset}");
            }
            Destroy(gameObject);
        }
    }
}
