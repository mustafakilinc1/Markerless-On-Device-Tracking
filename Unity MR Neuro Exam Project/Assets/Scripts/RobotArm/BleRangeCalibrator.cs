using System;
using UnityEngine;
using UnityEngine.UI;
using TMPro;

/// <summary>
/// Captures the physical arm's raw BLE sweep range and turns it into a 1:1
/// sensor→model mapping (<see cref="TelemetrySplatAvatarController.angleMultiplier"/> /
/// <see cref="TelemetrySplatAvatarController.angleOffset"/>). The multiplier is
/// always +1 or -1; the model limits are resized to match the measured BLE span.
///
/// Why this exists: those two numbers were hand-typed, and every auto-labeled
/// real capture is forward-kinematically derived from them plus the anchor pose.
/// A wrong mapping produces labels that are confidently wrong — the 2026-08 capture
/// set contains frames of a chair carrying three keypoints at confidence 1.0. This
/// is the first half of the calibrate → verify → capture loop that prevents that;
/// the second half is the alignment check (forearm rotation offset + FK preview).
///
/// Operator flow: press once, sweep the arm from one hard stop to the other, press
/// again. If the virtual arm then runs backwards, press Flip Direction.
///
/// Same wiring pattern as <see cref="Tracking.CaptureToggleUI"/> and
/// <see cref="BleTrackingController"/>: serialized Button + TMP_Text, listener added
/// in Start and removed in OnDestroy, label refreshed lazily in Update.
/// </summary>
public class BleRangeCalibrator : MonoBehaviour
{
    public enum CalibrationState { Idle, Recording, Calibrated }

    [Header("References")]
    [Tooltip("Controller whose angleMultiplier/angleOffset this calibration writes. Found automatically if left empty.")]
    [SerializeField] private TelemetrySplatAvatarController telemetryController;
    [SerializeField] private ForearmKeypointDetector forearmDetector;

    [Header("Calibrate Button")]
    [Tooltip("UI Button that starts/stops the sweep recording (on the CalibrationCanvas).")]
    [SerializeField] private Button calibrateButton;
    [Tooltip("Label on the calibrate button — shows live raw angle and the captured span.")]
    [SerializeField] private TMP_Text calibrateButtonLabel;

    [Header("Flip Direction Button")]
    [Tooltip("UI Button that inverts the mapping when the virtual arm moves opposite the real one.")]
    [SerializeField] private Button flipButton;
    [Tooltip("Label on the flip button.")]
    [SerializeField] private TMP_Text flipButtonLabel;

    [Header("Settings")]
    [Tooltip("Minimum raw sweep span (degrees) before a calibration is accepted. Guards against " +
             "a button press with no actual arm movement, which would divide by ~0.")]
    [SerializeField] private float minSweepSpanDeg = 40f;

    [Tooltip("Ignore samples this far (degrees) outside the running range — a single corrupt " +
             "packet at the wrong moment would otherwise define the whole mapping.")]
    [SerializeField] private float outlierRejectDeg = 30f;

    [Tooltip("How often the button label refreshes while recording (seconds).")]
    [SerializeField] private float labelRefreshInterval = 0.2f;

    [Header("Diagnostics (Read-Only)")]
    [SerializeField] private CalibrationState state = CalibrationState.Idle;
    [SerializeField] private float rawMinDeg;
    [SerializeField] private float rawMaxDeg;
    [SerializeField] private float lastRawDeg;
    [SerializeField] private int   sampleCount;
    [SerializeField] private bool  invertMapping = true;
    [SerializeField] private float manualOffsetNudgeDeg;
    [SerializeField] private int calibrationRevision;

    [Tooltip("Known mechanical angle used by Set Reference. Zero is the normal hard-stop reference for this rig.")]
    [SerializeField] private float referenceAngleDeg;

    private float  _lastLabelRefresh;
    private bool   _subscribed;
    private string _calibratedAtIso = "";

    // PlayerPrefs keys, mirroring the MRTrainer.SplatForearm.* convention in
    // TelemetrySplatAvatarController.
    private string PrefsRawMin => PK("RawMin");
    private string PrefsRawMax => PK("RawMax");
    private string PrefsMult => PK("Multiplier");
    private string PrefsOffset => PK("Offset");
    private string PrefsModelMin => PK("ModelMin");
    private string PrefsModelMax => PK("ModelMax");
    private string PrefsInvert => PK("Invert");
    private string PrefsSamples => PK("Samples");
    private string PrefsAtIso => PK("At");
    private string PrefsSaved => PK("Saved");
    private string PrefsNudge => PK("ManualOffsetNudgeDeg");
    private string PrefsRevision => PK("Revision");

    // Arm keeps the historical unprefixed keys (saved device calibration survives); the leg is namespaced.
    private static string PK(string name)
    {
        var rig = LimbRigManager.ActiveRigOrNull;
        return rig != null && rig.limb == Limb.Leg
            ? $"MRTrainer.BleCal.{(string.IsNullOrEmpty(rig.calibrationProfile) ? "leg" : rig.calibrationProfile)}.{name}"
            : "MRTrainer.BleCal." + name;
    }

    private bool _limbStarted;

    private void OnEnable() { LimbRigManager.LimbChanged += OnLimbChanged; }
    private void OnDisable() { LimbRigManager.LimbChanged -= OnLimbChanged; }

    /// <summary>Per-limb BLE mapping: drop the old limb's sweep state and load the new limb's saved mapping.</summary>
    private void OnLimbChanged(Limb limb)
    {
        var rig = LimbRigManager.ActiveRigOrNull;
        if (rig == null) return;
        if (!_limbStarted) { _limbStarted = true; if (limb == Limb.Arm) return; } // startup broadcast, arm: Start() loads it
        if (state == CalibrationState.Recording) { Unsubscribe(); state = CalibrationState.Idle; }
        telemetryController = rig.telemetry != null ? rig.telemetry : TelemetrySplatAvatarController.Active;
        rawMinDeg = rawMaxDeg = lastRawDeg = 0f;
        sampleCount = 0;
        _calibratedAtIso = "";
        state = CalibrationState.Idle;
        LoadCalibration();
        RefreshLabels();
        Debug.Log($"[BleRangeCalibrator] Limb -> {limb}: state={state}, keys '{PrefsSaved}'.");
    }

    // ── Public API ──────────────────────────────────────────

    public CalibrationState State => state;

    /// <summary>Raw sensor span captured by the last sweep (degrees).</summary>
    public float RawSpanDeg => rawMaxDeg - rawMinDeg;

    /// <summary>True when a sweep has produced a usable mapping (this session or a loaded one).</summary>
    public bool IsCalibrated => state == CalibrationState.Calibrated;

    public float RawMinDeg => rawMinDeg;
    public float RawMaxDeg => rawMaxDeg;
    public bool  InvertMapping => invertMapping;
    public int   SampleCount => sampleCount;
    public string CalibratedAtIso => _calibratedAtIso;
    public float ManualOffsetNudgeDeg => manualOffsetNudgeDeg;
    public int Revision => calibrationRevision;
    public float OffsetBaselineDeg => telemetryController != null
        ? telemetryController.angleOffset : 0f;
    public float EffectiveMappedAngleDeg
    {
        get
        {
            if (telemetryController == null) return 0f;
            BleMappingParams mapping = telemetryController.CurrentBleMapping;
            return BleAngleMapping.ToModelSpaceClamped(
                telemetryController.RawSensorAngle, in mapping);
        }
    }

    /// <summary>
    /// Runtime wiring entry point used by CaptureToggleUI. The shipped calibration
    /// canvas contains the styled Capture template; cloning it at runtime avoids a
    /// Unity 6 scene-save rewrite of unrelated layout-driven RectTransforms.
    /// </summary>
    public void Configure(
        TelemetrySplatAvatarController telemetry,
        Button calibrate,
        TMP_Text calibrateLabel,
        Button flip,
        TMP_Text flipLabel)
    {
        telemetryController = telemetry;
        calibrateButton = calibrate;
        calibrateButtonLabel = calibrateLabel;
        flipButton = flip;
        flipButtonLabel = flipLabel;
        RefreshLabels();
    }

    /// <summary>
    /// Calibration block for session.json, so every capture run records the mapping
    /// its labels were derived from.
    /// </summary>
    public string ToJson()
    {
        float mult = telemetryController != null ? telemetryController.angleMultiplier : 0f;
        float off  = telemetryController != null ? telemetryController.angleOffset : 0f;
        float lo   = telemetryController != null ? telemetryController.minAngleLimit : 0f;
        float hi   = telemetryController != null ? telemetryController.maxAngleLimit : 0f;
        return "{" +
            $"\"calibrated\":{(IsCalibrated ? "true" : "false")}," +
            VisionSweepJson() +
            $"\"raw_min_deg\":{rawMinDeg:F4}," +
            $"\"raw_max_deg\":{rawMaxDeg:F4}," +
            $"\"raw_span_deg\":{RawSpanDeg:F4}," +
            $"\"angle_multiplier\":{mult:F6}," +
            $"\"angle_offset\":{off:F6}," +
            $"\"manual_offset_nudge_deg\":{manualOffsetNudgeDeg:F6}," +
            $"\"effective_angle_offset\":{off + manualOffsetNudgeDeg:F6}," +
            $"\"revision\":{calibrationRevision}," +
            $"\"invert_mapping\":{(invertMapping ? "true" : "false")}," +
            $"\"model_min_deg\":{lo:F4}," +
            $"\"model_max_deg\":{hi:F4}," +
            $"\"sample_count\":{sampleCount}," +
            $"\"calibrated_at\":\"{_calibratedAtIso}\"" +
            "}";
    }

    private static string VisionSweepJson()
    {
        if (!VisionSweepCalibration.TryLoad(LimbRigManager.CurrentLimb, out var s)) return "\"vision_sweep\":null,";
        var ci = System.Globalization.CultureInfo.InvariantCulture;
        return string.Format(ci, "\"vision_sweep\":{{\"multiplier\":{0:F6},\"offset\":{1:F6},\"vision_min_deg\":{2:F3},\"vision_max_deg\":{3:F3},\"raw1_deg\":{4:F3},\"raw2_deg\":{5:F3},\"sweeps\":{6},\"residual_median_deg\":{7:F3},\"saved_utc\":\"{8}\",\"source\":\"{9}\"}},",
            s.multiplier, s.offset, s.visionMin, s.visionMax, s.raw1, s.raw2, s.sweepCount, s.residualMedian, s.savedUtc, s.source);
    }

    public void ToggleCalibration()
    {
        if (state == CalibrationState.Recording) StopRecording();
        else StartRecording();
    }

    public void StartRecording()
    {
        rawMinDeg = float.MaxValue;
        rawMaxDeg = float.MinValue;
        sampleCount = 0;
        state = CalibrationState.Recording;

        Subscribe();
        Debug.Log("[BleRangeCalibrator] Recording sweep — move the arm from one hard stop to the other, then press again.");
        RefreshLabels();
    }

    public void StopRecording()
    {
        Unsubscribe();

        if (sampleCount == 0)
        {
            state = CalibrationState.Idle;
            Debug.LogWarning("[BleRangeCalibrator] No BLE samples received — is the sensor connected? Calibration discarded.");
            RefreshLabels();
            return;
        }

        float span = RawSpanDeg;
        if (span < minSweepSpanDeg)
        {
            state = CalibrationState.Idle;
            Debug.LogWarning($"[BleRangeCalibrator] Sweep span {span:F1}° < required {minSweepSpanDeg:F1}° " +
                $"(raw {rawMinDeg:F1}…{rawMaxDeg:F1}, n={sampleCount}). The arm probably did not reach both " +
                "hard stops. Calibration discarded.");
            RefreshLabels();
            return;
        }

        ApplyMapping();
        VisionSweepCalibration.Clear(LimbRigManager.CurrentLimb, "Calibrate BLE re-run");
        calibrationRevision++;
        state = CalibrationState.Calibrated;
        _calibratedAtIso = DateTime.UtcNow.ToString("o");
        SaveCalibration();
        RefreshLabels();
    }

    /// <summary>
    /// Swap which raw endpoint maps to which model limit. Used when the virtual arm
    /// visibly runs opposite the physical one during alignment verification.
    /// </summary>
    public void FlipDirection()
    {
        invertMapping = !invertMapping;

        if (state == CalibrationState.Calibrated)
        {
            ApplyMapping();
            VisionSweepCalibration.Clear(LimbRigManager.CurrentLimb, "Flip Direction");
            calibrationRevision++;
            _calibratedAtIso = DateTime.UtcNow.ToString("o");
            SaveCalibration();
        }

        Debug.Log($"[BleRangeCalibrator] Direction flipped → invertMapping={invertMapping}");
        RefreshLabels();
    }

    /// <summary>Fine-trim the BLE zero without changing the mechanical/geometry mapping.</summary>
    public bool NudgeOffset(float deltaDeg)
    {
        if (!CanChangeReference()) return false;
        if (float.IsNaN(deltaDeg) || float.IsInfinity(deltaDeg)) return false;

        manualOffsetNudgeDeg = Mathf.Clamp(manualOffsetNudgeDeg + deltaDeg, -10f, 10f);
        calibrationRevision++;
        ApplyManualOffsetNudge();
        SaveCalibration();
        RefreshLabels();
        Debug.Log($"[BleRangeCalibrator] Manual BLE offset nudge → {manualOffsetNudgeDeg:+0.0;-0.0;0.0}° " +
            $"(revision {calibrationRevision}).");
        return true;
    }

    /// <summary>Capture the current sensor reading as the configured mechanical reference angle.</summary>
    public bool SetReferenceAngle()
    {
        if (!CanChangeReference() || telemetryController == null) return false;

        float raw = telemetryController.RawSensorAngle;
        var baselineMapping = new BleMappingParams(
            telemetryController.angleMultiplier,
            telemetryController.angleOffset,
            0f,
            telemetryController.minAngleLimit,
            telemetryController.maxAngleLimit);
        BleAngleMapping.ToModelSpace(raw, in baselineMapping,
            out float withoutNudge, out _);
        float requiredNudge = referenceAngleDeg - withoutNudge;
        if (Mathf.Abs(requiredNudge) > 10f)
        {
            Debug.LogWarning($"[BleRangeCalibrator] Reference would require {requiredNudge:F1}°; " +
                "limit is ±10°. Re-run the BLE sweep instead.");
            return false;
        }

        manualOffsetNudgeDeg = requiredNudge;
        calibrationRevision++;
        ApplyManualOffsetNudge();
        SaveCalibration();
        RefreshLabels();
        return true;
    }

    // ── Lifecycle ───────────────────────────────────────────

    private void Awake()
    {
        if (telemetryController == null)
            telemetryController = TelemetrySplatAvatarController.Active;
        if (forearmDetector == null)
            forearmDetector = FindFirstObjectByType<ForearmKeypointDetector>();
    }

    private void Start()
    {
        if (calibrateButton != null) calibrateButton.onClick.AddListener(ToggleCalibration);
        if (flipButton != null)      flipButton.onClick.AddListener(FlipDirection);

        LoadCalibration();
        RefreshLabels();
    }

    private void OnDestroy()
    {
        if (calibrateButton != null) calibrateButton.onClick.RemoveListener(ToggleCalibration);
        if (flipButton != null)      flipButton.onClick.RemoveListener(FlipDirection);
        Unsubscribe();
    }

    private void Update()
    {
        if (Time.unscaledTime - _lastLabelRefresh < labelRefreshInterval) return;
        RefreshLabels();
    }

    // ── Internals ───────────────────────────────────────────

    private void Subscribe()
    {
        if (_subscribed) return;
        var ble = HM10BluetoothManager.Instance;
        if (ble == null)
        {
            Debug.LogWarning("[BleRangeCalibrator] No HM10BluetoothManager instance — cannot record a sweep.");
            return;
        }
        ble.OnSensorDataReceived += OnSensorData;
        _subscribed = true;
    }

    private void Unsubscribe()
    {
        if (!_subscribed) return;
        var ble = HM10BluetoothManager.Instance;
        if (ble != null) ble.OnSensorDataReceived -= OnSensorData;
        _subscribed = false;
    }

    /// <summary>
    /// Tracks the raw (uncalibrated) min/max. Raw is deliberate: the whole point is to
    /// measure the sensor before any mapping is applied.
    /// </summary>
    private void OnSensorData(ArmSensorData data)
    {
        float raw = data.flexAngle;
        if (float.IsNaN(raw) || float.IsInfinity(raw)) return;

        lastRawDeg = raw;

        // Reject samples implausibly far outside the range established so far. The first
        // sample always seeds the range, so this only ever rejects later outliers.
        if (sampleCount > 0)
        {
            if (raw < rawMinDeg - outlierRejectDeg || raw > rawMaxDeg + outlierRejectDeg)
            {
                Debug.LogWarning($"[BleRangeCalibrator] Rejected outlier raw={raw:F1}° " +
                    $"(range so far {rawMinDeg:F1}…{rawMaxDeg:F1})");
                return;
            }
        }

        rawMinDeg = Mathf.Min(rawMinDeg, raw);
        rawMaxDeg = Mathf.Max(rawMaxDeg, raw);
        sampleCount++;
    }

    /// <summary>
    /// Maps the measured raw span into model space at a strict 1:1 scale. The destination
    /// endpoint associated with rawMin is kept fixed and the opposite model limit is
    /// resized to the measured span. This preserves the authored reference pose while
    /// ensuring one degree of BLE motion always produces one degree of model motion.
    /// </summary>
    private void ApplyMapping()
    {
        if (telemetryController == null)
        {
            Debug.LogError("[BleRangeCalibrator] No TelemetrySplatAvatarController — mapping not applied.");
            return;
        }

        float span = RawSpanDeg;
        if (Mathf.Abs(span) < 1e-3f) return;   // guarded by minSweepSpanDeg, belt-and-braces

        float modelMin;
        float modelMax;

        float mult, off;
        if (invertMapping)
        {
            // Keep the authored upper/reference endpoint fixed:
            // rawMin → modelMax, rawMax → modelMax - span.
            modelMax = telemetryController.maxAngleLimit;
            modelMin = modelMax - span;
            mult = -1f;
            off  = modelMax + rawMinDeg;
        }
        else
        {
            // Keep the authored lower/reference endpoint fixed:
            // rawMin → modelMin, rawMax → modelMin + span.
            modelMin = telemetryController.minAngleLimit;
            modelMax = modelMin + span;
            mult = 1f;
            off  = modelMin - rawMinDeg;
        }

        telemetryController.minAngleLimit = modelMin;
        telemetryController.maxAngleLimit = modelMax;
        telemetryController.angleMultiplier = mult;
        telemetryController.angleOffset     = off;
        ApplyManualOffsetNudge();

        Debug.Log($"[BleRangeCalibrator] Calibrated: raw [{rawMinDeg:F1}…{rawMaxDeg:F1}]° " +
            $"(span {span:F1}°, n={sampleCount}) → model [{modelMin:F1}…{modelMax:F1}]° | " +
            $"multiplier={mult:F4} offset={off:F2} invert={invertMapping} | " +
            $"check: raw {rawMinDeg:F1}→{rawMinDeg * mult + off:F1}°, raw {rawMaxDeg:F1}→{rawMaxDeg * mult + off:F1}°");
    }

    private void SaveCalibration()
    {
        PlayerPrefs.SetFloat(PrefsRawMin, rawMinDeg);
        PlayerPrefs.SetFloat(PrefsRawMax, rawMaxDeg);
        PlayerPrefs.SetInt(PrefsInvert, invertMapping ? 1 : 0);
        PlayerPrefs.SetInt(PrefsSamples, sampleCount);
        PlayerPrefs.SetString(PrefsAtIso, _calibratedAtIso);
        if (telemetryController != null)
        {
            PlayerPrefs.SetFloat(PrefsMult, telemetryController.angleMultiplier);
            PlayerPrefs.SetFloat(PrefsOffset, telemetryController.angleOffset);
            PlayerPrefs.SetFloat(PrefsModelMin, telemetryController.minAngleLimit);
            PlayerPrefs.SetFloat(PrefsModelMax, telemetryController.maxAngleLimit);
        }
        PlayerPrefs.SetInt(PrefsSaved, 1);
        PlayerPrefs.SetFloat(PrefsNudge, manualOffsetNudgeDeg);
        PlayerPrefs.SetInt(PrefsRevision, calibrationRevision);
        PlayerPrefs.Save();
    }

    private void LoadCalibration()
    {
        LoadCalibrationCore();
        // A saved vision-referenced sweep calibration wins over the +/-1 mapping re-derived above.
        VisionSweepCalibration.TryApply(LimbRigManager.CurrentLimb, telemetryController);
    }

    private void LoadCalibrationCore()
    {
        manualOffsetNudgeDeg = PlayerPrefs.GetFloat(PrefsNudge, 0f);
        calibrationRevision = PlayerPrefs.GetInt(PrefsRevision, 0);
        ApplyManualOffsetNudge();

        if (PlayerPrefs.GetInt(PrefsSaved, 0) != 1)
        {
            // No stored sweep: seed the direction from whatever the controller already
            // carries, so Flip Direction starts from the current behaviour rather than
            // an arbitrary default.
            if (telemetryController != null)
                invertMapping = telemetryController.angleMultiplier < 0f;
            ApplyManualOffsetNudge();
            return;
        }

        rawMinDeg     = PlayerPrefs.GetFloat(PrefsRawMin, 0f);
        rawMaxDeg     = PlayerPrefs.GetFloat(PrefsRawMax, 0f);
        invertMapping = PlayerPrefs.GetInt(PrefsInvert, 1) == 1;
        sampleCount   = PlayerPrefs.GetInt(PrefsSamples, 0);
        _calibratedAtIso = PlayerPrefs.GetString(PrefsAtIso, "");

        state = RawSpanDeg >= minSweepSpanDeg ? CalibrationState.Calibrated : CalibrationState.Idle;

        if (telemetryController != null && state == CalibrationState.Calibrated)
        {
            bool hasSavedModelRange = PlayerPrefs.HasKey(PrefsModelMin)
                                   && PlayerPrefs.HasKey(PrefsModelMax);
            if (hasSavedModelRange)
            {
                telemetryController.minAngleLimit = PlayerPrefs.GetFloat(
                    PrefsModelMin, telemetryController.minAngleLimit);
                telemetryController.maxAngleLimit = PlayerPrefs.GetFloat(
                    PrefsModelMax, telemetryController.maxAngleLimit);
            }

            // Recalculate instead of trusting a legacy saved multiplier. This migrates
            // older variable-scale calibrations to the required +/-1 mapping. When a
            // new-format model range was loaded, ApplyMapping preserves that same range.
            ApplyMapping();
            SaveCalibration();
        }

        Debug.Log($"[BleRangeCalibrator] Loaded saved calibration: raw [{rawMinDeg:F1}…{rawMaxDeg:F1}]° " +
            $"invert={invertMapping} n={sampleCount} at={_calibratedAtIso}");
    }

    public void ClearCalibration()
    {
        PlayerPrefs.DeleteKey(PrefsRawMin);
        PlayerPrefs.DeleteKey(PrefsRawMax);
        PlayerPrefs.DeleteKey(PrefsMult);
        PlayerPrefs.DeleteKey(PrefsOffset);
        PlayerPrefs.DeleteKey(PrefsModelMin);
        PlayerPrefs.DeleteKey(PrefsModelMax);
        PlayerPrefs.DeleteKey(PrefsInvert);
        PlayerPrefs.DeleteKey(PrefsSamples);
        PlayerPrefs.DeleteKey(PrefsAtIso);
        PlayerPrefs.DeleteKey(PrefsSaved);
        PlayerPrefs.DeleteKey(PrefsNudge);
        PlayerPrefs.DeleteKey(PrefsRevision);
        PlayerPrefs.Save();

        rawMinDeg = rawMaxDeg = 0f;
        sampleCount = 0;
        _calibratedAtIso = "";
        manualOffsetNudgeDeg = 0f;
        calibrationRevision = 0;
        ApplyManualOffsetNudge();
        state = CalibrationState.Idle;
        RefreshLabels();
    }

    private void RefreshLabels()
    {
        _lastLabelRefresh = Time.unscaledTime;

        if (calibrateButtonLabel != null)
        {
            switch (state)
            {
                case CalibrationState.Recording:
                    calibrateButtonLabel.text = sampleCount > 0
                        ? $"Stop Sweep  raw {lastRawDeg:F0} deg [{rawMinDeg:F0}..{rawMaxDeg:F0}] n={sampleCount}"
                        : "Stop Sweep  (waiting for BLE...)";
                    break;
                case CalibrationState.Calibrated:
                    calibrateButtonLabel.text = $"Calibrate BLE  {EffectiveMappedAngleDeg:F1}° " +
                        $"offset {manualOffsetNudgeDeg:+0.0;-0.0;0.0}°  span {RawSpanDeg:F0}°";
                    break;
                default:
                    calibrateButtonLabel.text = "Calibrate BLE";
                    break;
            }
        }

        if (flipButtonLabel != null)
            flipButtonLabel.text = invertMapping ? "Flip Direction (inverted)" : "Flip Direction (normal)";
    }

    private bool CanChangeReference()
    {
        if (forearmDetector != null && forearmDetector.CaptureEnabled)
        {
            Debug.LogWarning("[BleRangeCalibrator] BLE reference cannot change during capture.");
            return false;
        }
        return true;
    }

    private void ApplyManualOffsetNudge()
    {
        if (telemetryController != null)
            telemetryController.BleManualOffsetNudgeDeg = manualOffsetNudgeDeg;
    }
}
