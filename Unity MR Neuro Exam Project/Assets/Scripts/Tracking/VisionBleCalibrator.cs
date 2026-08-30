using System;
using System.Globalization;
using System.IO;
using System.Security.Cryptography;
using System.Text;
using System.Text.RegularExpressions;
using TMPro;
using UnityEngine;
using UnityEngine.UI;

/// <summary>
/// Owns the guided BLE-grounded vision calibration, persistence, and silent-witness
/// verification. Callback paths only append to preallocated arrays; solving and I/O run
/// after recording has stopped.
/// </summary>
public class VisionBleCalibrator : MonoBehaviour
{
    public enum CalibrationState
    {
        Idle,
        RecordingFit,
        RecordingHoldout,
        Fitting,
        Fitted,
        Rejected,
        Applied,
        Verifying,
        Verified,
        VerifyPoor,
        Stale,
    }

    private const int ObservationCapacity = 2048;
    private const int BleCapacity = 8192;
    private const int VerifyCapacity = 2048;
    private const float RejectedLabelDurationSec = 8f;

    [Header("References")]
    [SerializeField] private HingeAngleEstimator hingeEstimator;
    [SerializeField] private KalmanPoseFusion poseFusion;
    [SerializeField] private ForearmKeypointDetector forearmDetector;
    [SerializeField] private TelemetrySplatAvatarController telemetryController;
    [SerializeField] private BleRangeCalibrator bleRangeCalibrator;
    [SerializeField] private Button calibrationButton;
    [SerializeField] private TMP_Text calibrationButtonLabel;

    [Header("Procedure")]
    [SerializeField] private VisionCalibrationSettings settings = new VisionCalibrationSettings();
    [SerializeField] private float verifyDurationSec = 60f;

    [Header("Diagnostics (Read-Only)")]
    [SerializeField] private CalibrationState state = CalibrationState.Idle;
    [SerializeField] private int observationCount;
    [SerializeField] private int bleSampleCount;
    [SerializeField] private float liveVisionSpanDeg;
    [SerializeField] private float liveBleSpanDeg;
    [SerializeField] private float liveRateP90DegPerSec;
    [SerializeField] private int livePositiveDirectionCount;
    [SerializeField] private int liveNegativeDirectionCount;
    [SerializeField] private string lastStatus = "";

    private readonly VisionCalibrationObservation[] _observations =
        new VisionCalibrationObservation[ObservationCapacity];
    private readonly VisionBleSample[] _bleRing = new VisionBleSample[BleCapacity];
    private int _bleHead;
    private readonly float[] _verifyResiduals = new float[VerifyCapacity];
    private readonly float[] _verifyTimestamps = new float[VerifyCapacity];
    private readonly float[] _liveRates = new float[1024];
    private int _verifyCount;

    private bool _bleSubscribed;
    private bool _estimatorSubscribed;
    private float _recordingStarted;
    private float _verifyStarted;
    private float _rejectedAt;
    private float _lastUiRefresh;
    private float _lastObservationRealtime = float.NegativeInfinity;
    private HingeObservation _lastObservation;
    private VisionCalibrationSolveResult _lastSolve;
    private VisionCalibrationProfile _candidateProfile;
    private VisionCalibrationProfile _activeProfile;
    private MappingSnapshot _mappingAtStart;

    private struct MappingSnapshot
    {
        public float Multiplier, Offset, Nudge, Min, Max;
        public int Revision;
    }

    public CalibrationState State => state;
    public VisionCalibrationProfile ActiveProfile => _activeProfile;
    public string SessionProfileJson => _activeProfile != null
        ? JsonUtility.ToJson(_activeProfile) : "null";
    public string HudStatus => BuildShortStatus();
    public string MonitorStatus => BuildMonitorStatus();

    public void Configure(Button button, TMP_Text label)
    {
        if (calibrationButton != null)
            calibrationButton.onClick.RemoveListener(OnCalibrationButtonPressed);
        calibrationButton = button;
        calibrationButtonLabel = label;
        if (calibrationButton != null)
            calibrationButton.onClick.AddListener(OnCalibrationButtonPressed);
        RefreshLabel();
    }

    private void Awake()
    {
        ResolveReferences();
    }

    private void Start()
    {
        ResolveReferences();
        Subscribe();
        LoadPersistedProfile();
        RefreshLabel();
    }

    private void OnEnable()
    {
        Subscribe();
    }

    private void OnDisable()
    {
        AbortAndRestore("calibrator disabled");
        Unsubscribe();
    }

    private void OnDestroy()
    {
        AbortAndRestore("calibrator destroyed");
        Unsubscribe();
        if (calibrationButton != null)
            calibrationButton.onClick.RemoveListener(OnCalibrationButtonPressed);
    }

    private void OnApplicationFocus(bool hasFocus)
    {
        if (!hasFocus && (IsRecording || state == CalibrationState.Verifying))
            AbortAndRestore("focus lost; EKF was reset");
    }

    private void Update()
    {
        if (!_bleSubscribed) TrySubscribeBle();
        if (!_estimatorSubscribed) TrySubscribeEstimator();

        if (IsRecording)
        {
            float elapsed = Time.realtimeSinceStartup - _recordingStarted;
            state = elapsed < settings.fitDurationSec
                ? CalibrationState.RecordingFit : CalibrationState.RecordingHoldout;
            if (elapsed >= settings.fitDurationSec + settings.holdoutDurationSec)
                StopRecordingAndFit();
        }
        else if (state == CalibrationState.Verifying)
        {
            if (!BleReady())
            {
                AbortAndRestore("BLE disconnected during verification");
            }
            else if (Time.realtimeSinceStartup - _verifyStarted >= verifyDurationSec)
            {
                StopVerification();
            }
        }
        else if (state == CalibrationState.Rejected
            && Time.unscaledTime - _rejectedAt >= RejectedLabelDurationSec)
        {
            state = _activeProfile != null ? CalibrationState.Applied : CalibrationState.Idle;
        }

        if (Time.unscaledTime - _lastUiRefresh >= 0.2f)
        {
            _lastUiRefresh = Time.unscaledTime;
            if (IsRecording) UpdateLiveCoverage();
            RefreshLabel();
        }
    }

    private bool IsRecording => state == CalibrationState.RecordingFit
        || state == CalibrationState.RecordingHoldout;

    public void OnCalibrationButtonPressed()
    {
        switch (state)
        {
            case CalibrationState.RecordingFit:
            case CalibrationState.RecordingHoldout:
                AbortAndRestore("recording cancelled");
                break;
            case CalibrationState.Fitted:
                ApplyCandidate();
                break;
            case CalibrationState.Applied:
            case CalibrationState.Verified:
            case CalibrationState.VerifyPoor:
                StartVerification();
                break;
            case CalibrationState.Verifying:
                AbortAndRestore("verification cancelled");
                break;
            default:
                StartRecording();
                break;
        }
    }

    public bool StartRecording()
    {
        string readiness = FirstReadinessFailure();
        if (!string.IsNullOrEmpty(readiness))
        {
            lastStatus = readiness;
            RefreshLabel();
            return false;
        }

        observationCount = 0;
        bleSampleCount = 0;
        _bleHead = 0;
        _recordingStarted = Time.realtimeSinceStartup;
        _mappingAtStart = CaptureMapping();
        _candidateProfile = null;
        _lastSolve = null;
        liveVisionSpanDeg = liveBleSpanDeg = liveRateP90DegPerSec = 0f;
        livePositiveDirectionCount = liveNegativeDirectionCount = 0;
        state = CalibrationState.RecordingFit;
        poseFusion.SetRoutingMode(HingeRoutingMode.CalibrationFit);
        lastStatus = "Keep swinging smoothly in both directions.";
        return true;
    }

    private void StopRecordingAndFit()
    {
        poseFusion.SetRoutingMode(HingeRoutingMode.BleAuthoritative);
        if (!MappingMatches(_mappingAtStart, CaptureMapping()))
        {
            RejectRun(VisionCalibrationRejectReason.BleMappingChanged,
                "BLE mapping changed during recording; run again without nudging or recalibrating BLE.");
            return;
        }

        state = CalibrationState.Fitting;
        try
        {
            VisionBleSample[] ble = CopyBleChronological();
            var observations = new VisionCalibrationObservation[observationCount];
            Array.Copy(_observations, observations, observationCount);
            settings.physicalMinDeg = Mathf.Min(
                telemetryController.minAngleLimit, telemetryController.maxAngleLimit);
            settings.physicalMaxDeg = Mathf.Max(
                telemetryController.minAngleLimit, telemetryController.maxAngleLimit);
            _lastSolve = VisionBleCalibrationSolver.Solve(
                observations, observationCount, ble, ble.Length, settings);
            PopulateIdentity(_lastSolve.Profile);
            WriteSweepFiles(observations, ble, _lastSolve);

            if (_lastSolve.Profile.accepted)
            {
                _candidateProfile = _lastSolve.Profile;
                state = CalibrationState.Fitted;
                lastStatus = "Holdout passed; press to apply.";
            }
            else
            {
                RejectRun(_lastSolve.RejectReason, _lastSolve.Profile.rejection_reason);
            }
        }
        catch (Exception exception)
        {
            Debug.LogException(exception);
            RejectRun(VisionCalibrationRejectReason.InvalidInput,
                $"Calibration failed: {exception.Message}");
        }
    }

    public bool ApplyCandidate()
    {
        string reason;
        if (_candidateProfile == null)
        {
            lastStatus = "Cannot apply: no accepted candidate";
            return false;
        }
        if (!VisionBleCalibrationSolver.ValidateProfile(_candidateProfile, out reason))
        {
            lastStatus = $"Cannot apply: {reason}";
            return false;
        }
        if (!IdentityMatches(_candidateProfile, out reason))
        {
            state = CalibrationState.Stale;
            lastStatus = $"STALE ({reason}) — re-run";
            return false;
        }

        ApplyProfile(_candidateProfile);
        SaveProfileAtomic(_candidateProfile, archive: true);
        _activeProfile = _candidateProfile;
        _candidateProfile = null;
        state = CalibrationState.Applied;
        lastStatus = "Vision calibration applied; press to verify vision-only routing.";
        return true;
    }

    public bool StartVerification()
    {
        if (_activeProfile == null || !BleReady() || poseFusion == null)
        {
            lastStatus = "Verification needs an applied profile and fresh BLE.";
            return false;
        }
        if (forearmDetector != null && forearmDetector.CaptureEnabled)
        {
            lastStatus = "Stop capture before solo verification.";
            return false;
        }

        _verifyCount = 0;
        _verifyStarted = Time.realtimeSinceStartup;
        state = CalibrationState.Verifying;
        poseFusion.SetRoutingMode(HingeRoutingMode.SoloVerify);
        lastStatus = "BLE is answer-key only; keep swinging.";
        return true;
    }

    public void StopVerification()
    {
        if (state != CalibrationState.Verifying) return;
        poseFusion.SetRoutingMode(HingeRoutingMode.BleAuthoritative);
        if (_verifyCount < 2)
        {
            state = CalibrationState.VerifyPoor;
            lastStatus = "SOLO failed: too few scored observations.";
            return;
        }

        Array.Sort(_verifyResiduals, 0, _verifyCount);
        float median = QuantileSorted(_verifyResiduals, _verifyCount, 0.50f);
        float p95 = QuantileSorted(_verifyResiduals, _verifyCount, 0.95f);
        float maxGap = 0f;
        for (int i = 1; i < _verifyCount; i++)
            maxGap = Mathf.Max(maxGap, _verifyTimestamps[i] - _verifyTimestamps[i - 1]);
        float baseline = Mathf.Max(0.001f, _activeProfile.holdout_median_abs_fitted);
        float ratio = median / baseline;

        _activeProfile.stage2_complete = true;
        _activeProfile.stage2_median_abs_deg = median;
        _activeProfile.stage2_p95_abs_deg = p95;
        _activeProfile.stage2_max_gap_sec = maxGap;
        _activeProfile.stage2_ratio = ratio;
        _activeProfile.stage2_final_hinge_covariance = poseFusion.HingeCovariance;
        _activeProfile.stage2_final_kalman_gain = poseFusion.LastVisualHingeKalmanGain;
        if (ratio <= 1.3f && maxGap <= 2f)
        {
            _activeProfile.stage2_verdict = "benign";
            state = CalibrationState.Verified;
        }
        else if (ratio <= 2.5f && maxGap <= 2f)
        {
            _activeProfile.stage2_verdict = "bounded_crop_prior_degradation";
            state = CalibrationState.Verified;
        }
        else
        {
            _activeProfile.stage2_verdict = "framing_problem_not_fit";
            state = CalibrationState.VerifyPoor;
        }
        SaveProfileAtomic(_activeProfile, archive: false);
        lastStatus = _activeProfile.stage2_verdict;
    }

    private void AbortAndRestore(string reason)
    {
        if (!IsRecording && state != CalibrationState.Verifying) return;
        if (poseFusion != null)
            poseFusion.SetRoutingMode(HingeRoutingMode.BleAuthoritative);
        state = _activeProfile != null ? CalibrationState.Applied : CalibrationState.Idle;
        lastStatus = reason;
    }

    private void OnHingeObservation(HingeObservation observation)
    {
        _lastObservation = observation;
        _lastObservationRealtime = Time.realtimeSinceStartup;
        if (IsRecording && observationCount < ObservationCapacity)
        {
            _observations[observationCount++] = new VisionCalibrationObservation
            {
                CaptureTimestamp = observation.CaptureTimestamp,
                EmitTimestamp = observation.EmitTimestamp,
                RawAngleDeg = observation.RawDirectModelAngleDeg,
                RawConfidence = observation.RawConfidence,
                ScaledConfidence = observation.ScaledConfidence,
                KeypointDisagreementPx = observation.KeypointDisagreementPx,
                TipConfidence = observation.TipConfidence,
                MidConfidence = observation.MidConfidence,
                HingeConfidence = observation.HingeConfidence,
                Source = observation.Source,
                RejectReason = observation.RejectReason,
                PassedEstimatorGates = observation.PassedEstimatorGates,
                WasClamped = observation.WasClamped,
                CropRect = observation.CropRect,
                Trust = observation.TrustFlags,
            };
        }

        if (state == CalibrationState.Verifying && _verifyCount < VerifyCapacity
            && observation.PassedEstimatorGates
            && observation.Source == HingeObservationSource.DirectModel
            && TryInterpolateBle(observation.EmitTimestamp, out VisionBleSample truth))
        {
            _verifyResiduals[_verifyCount] = Mathf.Abs(
                poseFusion.FusedHingeAngle - truth.ModelUnclampedDeg);
            _verifyTimestamps[_verifyCount] = observation.EmitTimestamp;
            _verifyCount++;
        }
    }

    private void OnBleData(ArmSensorData data)
    {
        float timestamp = Time.realtimeSinceStartup;
        BleMappingParams mapping = BleAngleMapping.FromController(telemetryController);
        BleAngleMapping.ToModelSpace(data.flexAngle, in mapping,
            out float unclamped, out float clamped);
        var sample = new VisionBleSample
        {
            Timestamp = timestamp,
            RawDeg = data.flexAngle,
            ModelUnclampedDeg = unclamped,
            ModelClampedDeg = clamped,
            WasClamped = !Mathf.Approximately(unclamped, clamped),
        };
        int write = (_bleHead + bleSampleCount) % BleCapacity;
        if (bleSampleCount == BleCapacity)
        {
            _bleHead = (_bleHead + 1) % BleCapacity;
            write = (_bleHead + bleSampleCount - 1) % BleCapacity;
        }
        else
        {
            bleSampleCount++;
        }
        _bleRing[write] = sample;
    }

    private void UpdateLiveCoverage()
    {
        float minVision = float.PositiveInfinity, maxVision = float.NegativeInfinity;
        for (int i = 0; i < observationCount; i++)
        {
            float value = _observations[i].RawAngleDeg;
            if (!float.IsNaN(value) && !float.IsInfinity(value))
            { minVision = Mathf.Min(minVision, value); maxVision = Mathf.Max(maxVision, value); }
        }
        liveVisionSpanDeg = minVision <= maxVision ? maxVision - minVision : 0f;
        if (bleSampleCount < 2) return;
        float minBle = float.PositiveInfinity, maxBle = float.NegativeInfinity;
        int rateCount = 0;
        livePositiveDirectionCount = liveNegativeDirectionCount = 0;
        for (int i = 0; i < bleSampleCount; i++)
        {
            VisionBleSample sample = GetBleLogical(i);
            minBle = Mathf.Min(minBle, sample.ModelUnclampedDeg);
            maxBle = Mathf.Max(maxBle, sample.ModelUnclampedDeg);
        }
        for (int i = 0; i < observationCount && rateCount < _liveRates.Length; i++)
        {
            float timestamp = _observations[i].CaptureTimestamp;
            if (!TryInterpolateBle(timestamp - 0.04f, out VisionBleSample before)
                || !TryInterpolateBle(timestamp + 0.04f, out VisionBleSample after))
                continue;
            float rate = (after.ModelUnclampedDeg - before.ModelUnclampedDeg) / 0.08f;
            _liveRates[rateCount++] = Mathf.Abs(rate);
            if (rate > 30f) livePositiveDirectionCount++;
            if (rate < -30f) liveNegativeDirectionCount++;
        }
        liveBleSpanDeg = maxBle - minBle;
        if (rateCount > 0)
        {
            Array.Sort(_liveRates, 0, rateCount);
            liveRateP90DegPerSec = QuantileSorted(_liveRates, rateCount, 0.90f);
        }
    }

    private string FirstReadinessFailure()
    {
        if (!BleReady()) return "Calibrate Vision (no BLE)";
        if (bleRangeCalibrator == null || !bleRangeCalibrator.IsCalibrated)
            return "Calibrate Vision (calibrate BLE first)";
        if (forearmDetector == null || !forearmDetector.AlignmentConfirmed)
            return "Calibrate Vision (confirm alignment first)";
        if (poseFusion == null || !poseFusion.IsVisionTracking)
            return "Calibrate Vision (start vision tracking)";
        if (Time.realtimeSinceStartup - _lastObservationRealtime > 2f
            || _lastObservation.Source != HingeObservationSource.DirectModel)
            return "Calibrate Vision (no NN angle)";
        return "";
    }

    private bool BleReady()
    {
        return HM10BluetoothManager.Instance != null
            && HM10BluetoothManager.Instance.ConnectionState == BLEConnectionState.Ready
            && telemetryController != null
            && telemetryController.HasFreshBleData;
    }

    private void ResolveReferences()
    {
        if (hingeEstimator == null) hingeEstimator = FindFirstObjectByType<HingeAngleEstimator>();
        if (poseFusion == null) poseFusion = FindFirstObjectByType<KalmanPoseFusion>();
        if (forearmDetector == null) forearmDetector = FindFirstObjectByType<ForearmKeypointDetector>();
        if (telemetryController == null) telemetryController = FindFirstObjectByType<TelemetrySplatAvatarController>();
        if (bleRangeCalibrator == null) bleRangeCalibrator = FindFirstObjectByType<BleRangeCalibrator>();
    }

    private void Subscribe()
    {
        ResolveReferences();
        TrySubscribeEstimator();
        TrySubscribeBle();
    }

    private void TrySubscribeEstimator()
    {
        if (_estimatorSubscribed || hingeEstimator == null) return;
        hingeEstimator.OnHingeObservation += OnHingeObservation;
        _estimatorSubscribed = true;
    }

    private void TrySubscribeBle()
    {
        if (_bleSubscribed || HM10BluetoothManager.Instance == null) return;
        HM10BluetoothManager.Instance.OnSensorDataReceived += OnBleData;
        _bleSubscribed = true;
    }

    private void Unsubscribe()
    {
        if (_estimatorSubscribed && hingeEstimator != null)
            hingeEstimator.OnHingeObservation -= OnHingeObservation;
        if (_bleSubscribed && HM10BluetoothManager.Instance != null)
            HM10BluetoothManager.Instance.OnSensorDataReceived -= OnBleData;
        _estimatorSubscribed = _bleSubscribed = false;
    }

    private MappingSnapshot CaptureMapping()
    {
        return new MappingSnapshot
        {
            Multiplier = telemetryController != null ? telemetryController.angleMultiplier : 1f,
            Offset = telemetryController != null ? telemetryController.angleOffset : 0f,
            Nudge = bleRangeCalibrator != null ? bleRangeCalibrator.ManualOffsetNudgeDeg : 0f,
            Revision = bleRangeCalibrator != null ? bleRangeCalibrator.Revision : 0,
            Min = telemetryController != null ? telemetryController.minAngleLimit : 0f,
            Max = telemetryController != null ? telemetryController.maxAngleLimit : 0f,
        };
    }

    private static bool MappingMatches(MappingSnapshot a, MappingSnapshot b)
    {
        return Mathf.Approximately(a.Multiplier, b.Multiplier)
            && Mathf.Approximately(a.Offset, b.Offset)
            && Mathf.Approximately(a.Nudge, b.Nudge)
            && a.Revision == b.Revision
            && Mathf.Approximately(a.Min, b.Min)
            && Mathf.Approximately(a.Max, b.Max);
    }

    private void PopulateIdentity(VisionCalibrationProfile profile)
    {
        string provenance = forearmDetector != null ? forearmDetector.ModelProvenanceJson : "";
        profile.onnx_sha256 = ExtractJsonValue(provenance, "onnx_sha256");
        profile.angle_head = ExtractJsonValue(provenance, "angle_head");
        profile.predict_angle = ExtractJsonValue(provenance, "predict_angle");
        profile.outputs = ExtractJsonArray(provenance, "outputs");
        MappingSnapshot mapping = CaptureMapping();
        profile.ble_multiplier = mapping.Multiplier;
        profile.ble_offset_baseline = mapping.Offset;
        profile.ble_manual_nudge_deg = mapping.Nudge;
        profile.ble_revision = mapping.Revision;
        profile.model_min_limit = mapping.Min;
        profile.model_max_limit = mapping.Max;
        profile.crop_policy_version = Sha256(forearmDetector != null
            ? forearmDetector.CropPolicyFingerprintSource : "");
        profile.source = "DirectModel";
    }

    private bool IdentityMatches(VisionCalibrationProfile profile, out string reason)
    {
        var current = new VisionCalibrationProfile();
        PopulateIdentity(current);
        if (profile.onnx_sha256 != current.onnx_sha256) { reason = "model changed"; return false; }
        if (profile.angle_head != current.angle_head || profile.predict_angle != current.predict_angle
            || profile.outputs != current.outputs) { reason = "model outputs changed"; return false; }
        if (!Mathf.Approximately(profile.ble_multiplier, current.ble_multiplier)
            || !Mathf.Approximately(profile.ble_offset_baseline, current.ble_offset_baseline)
            || !Mathf.Approximately(profile.ble_manual_nudge_deg, current.ble_manual_nudge_deg)
            || profile.ble_revision != current.ble_revision) { reason = "BLE mapping changed"; return false; }
        if (!Mathf.Approximately(profile.model_min_limit, current.model_min_limit)
            || !Mathf.Approximately(profile.model_max_limit, current.model_max_limit))
        { reason = "model limits changed"; return false; }
        if (profile.crop_policy_version != current.crop_policy_version)
        { reason = "crop policy changed"; return false; }
        reason = "";
        return true;
    }

    private void ApplyProfile(VisionCalibrationProfile profile)
    {
        hingeEstimator.SetVisionAngleCalibration(profile.gain, profile.bias);
        poseFusion.SetVisionLatencyOffset(profile.latency_offset_sec);
        poseFusion.SetVisualHingeNoise(profile.noise_std_deg);
    }

    private void LoadPersistedProfile()
    {
        Directory.CreateDirectory(CalibrationDirectory);
        string[] candidates = { ProfilePath, ProfilePath + ".bak" };
        string lastReason = "";
        foreach (string path in candidates)
        {
            if (!File.Exists(path)) continue;
            try
            {
                VisionCalibrationProfile profile = JsonUtility.FromJson<VisionCalibrationProfile>(
                    File.ReadAllText(path));
                if (!VisionBleCalibrationSolver.ValidateProfile(profile, out lastReason)) continue;
                if (!IdentityMatches(profile, out lastReason)) continue;
                ApplyProfile(profile);
                _activeProfile = profile;
                state = CalibrationState.Applied;
                lastStatus = path.EndsWith(".bak", StringComparison.OrdinalIgnoreCase)
                    ? "Loaded last-known-good backup profile." : "Loaded vision calibration profile.";
                return;
            }
            catch (Exception exception)
            {
                lastReason = exception.Message;
            }
        }
        hingeEstimator?.SetVisionAngleCalibration(1f, 0f);
        poseFusion?.SetVisionLatencyOffset(0f);
        if (!string.IsNullOrEmpty(lastReason))
        {
            state = CalibrationState.Stale;
            lastStatus = $"STALE ({lastReason}) — scoring under identity";
        }
    }

    private void SaveProfileAtomic(VisionCalibrationProfile profile, bool archive)
    {
        Directory.CreateDirectory(CalibrationDirectory);
        string temporary = ProfilePath + ".tmp";
        string json = JsonUtility.ToJson(profile, true);
        using (var stream = new FileStream(temporary, FileMode.Create, FileAccess.Write, FileShare.None))
        using (var writer = new StreamWriter(stream, new UTF8Encoding(false)))
        {
            writer.Write(json);
            writer.Flush();
            stream.Flush(true);
        }
        if (File.Exists(ProfilePath))
            File.Replace(temporary, ProfilePath, ProfilePath + ".bak");
        else
            File.Move(temporary, ProfilePath);
        if (archive)
        {
            string history = Path.Combine(CalibrationDirectory, "history");
            Directory.CreateDirectory(history);
            File.WriteAllText(Path.Combine(history,
                $"vision_calibration_{DateTime.UtcNow:yyyyMMdd_HHmmss}.json"), json);
        }
    }

    private void WriteSweepFiles(VisionCalibrationObservation[] observations,
        VisionBleSample[] ble, VisionCalibrationSolveResult solve)
    {
        Directory.CreateDirectory(CalibrationDirectory);
        string stamp = DateTime.UtcNow.ToString("yyyyMMdd_HHmmss", CultureInfo.InvariantCulture);
        string csvPath = Path.Combine(CalibrationDirectory, $"vision_cal_{stamp}.csv");
        var csv = new StringBuilder(256 * Mathf.Max(1, solve.PairedSampleCount));
        csv.AppendLine($"# verdict={solve.Profile.verdict},reason={solve.Profile.rejection_reason}," +
            $"gain={solve.Profile.gain:F6},bias={solve.Profile.bias:F6}," +
            $"tau={solve.Profile.latency_offset_sec:F6},sigma={solve.Profile.noise_std_deg:F6}");
        csv.AppendLine("idx,segment,capture_t,emit_t,ble_t_used,gap_prev_ms,gap_next_ms," +
            "raw_model_angle_deg,corrected_angle_deg,emitted_angle_deg,was_clamped," +
            "raw_conf,scaled_conf,source,passed_estimator_gates,reject_reason," +
            "ble_raw_deg,ble_model_unclamped_deg,ble_model_clamped_deg,ble_clamped,ble_rate_deg_s," +
            "kp_disagreement_px,tip_conf,mid_conf,hinge_conf,trust_bits," +
            "arc_framed,crop_in_dist,crop_x,crop_y,crop_w,crop_h," +
            "resid_identity_deg,resid_fitted_deg,huber_weight,inlier,used_in_fit");
        for (int i = 0; i < solve.PairedSampleCount; i++)
        {
            VisionCalibrationPairedSample pair = solve.PairedSamples[i];
            VisionCalibrationObservation observation = observations[pair.ObservationIndex];
            float corrected = solve.Profile.gain * observation.RawAngleDeg + solve.Profile.bias;
            float scale = Mathf.Max(1f, solve.Profile.residual_mad_sigma_deg);
            float abs = Mathf.Abs(pair.FittedResidualDeg);
            float weight = abs <= 1.345f * scale ? 1f : 1.345f * scale / abs;
            bool inlier = abs <= 2.5f * scale;
            csv.Append(pair.ObservationIndex).Append(',')
                .Append(pair.Holdout ? "holdout" : "fit").Append(',')
                .Append(F(observation.CaptureTimestamp)).Append(',').Append(F(observation.EmitTimestamp)).Append(',')
                .Append(F(pair.BleTimestampUsed)).Append(',').Append(F(pair.GapBeforeSec * 1000f)).Append(',')
                .Append(F(pair.GapAfterSec * 1000f)).Append(',').Append(F(observation.RawAngleDeg)).Append(',')
                .Append(F(corrected)).Append(',').Append(F(corrected)).Append(',').Append(observation.WasClamped ? 1 : 0).Append(',')
                .Append(F(observation.RawConfidence)).Append(',').Append(F(observation.ScaledConfidence)).Append(',')
                .Append(observation.Source).Append(',').Append(observation.PassedEstimatorGates ? 1 : 0).Append(',')
                .Append(observation.RejectReason).Append(',').Append(F(pair.BleRawDeg)).Append(',')
                .Append(F(pair.BleModelUnclampedDeg)).Append(',').Append(F(pair.BleModelClampedDeg)).Append(',')
                .Append(pair.BleWasClamped ? 1 : 0).Append(',').Append(F(pair.BleRateDegPerSec)).Append(',')
                .Append(F(observation.KeypointDisagreementPx)).Append(',')
                .Append(F(observation.TipConfidence)).Append(',')
                .Append(F(observation.MidConfidence)).Append(',')
                .Append(F(observation.HingeConfidence)).Append(',')
                .Append((int)observation.Trust).Append(',')
                .Append((observation.Trust & FrameTrust.ArcCropValid) != 0 ? 1 : 0).Append(',')
                .Append((observation.Trust & FrameTrust.CropInDistribution) != 0 ? 1 : 0).Append(',')
                .Append(observation.CropRect.x).Append(',').Append(observation.CropRect.y).Append(',')
                .Append(observation.CropRect.width).Append(',').Append(observation.CropRect.height).Append(',')
                .Append(F(pair.IdentityResidualDeg)).Append(',').Append(F(pair.FittedResidualDeg)).Append(',')
                .Append(F(weight)).Append(',').Append(inlier ? 1 : 0).Append(',').Append(pair.UsedInFit ? 1 : 0)
                .AppendLine();
        }
        File.WriteAllText(csvPath, csv.ToString());

        var tauCsv = new StringBuilder();
        tauCsv.AppendLine("tau_sec,objective");
        if (solve.TauSeconds != null)
            for (int i = 0; i < solve.TauSeconds.Length; i++)
                tauCsv.Append(F(solve.TauSeconds[i])).Append(',')
                    .Append(F(solve.TauObjective[i])).AppendLine();
        File.WriteAllText(Path.Combine(CalibrationDirectory,
            $"vision_cal_{stamp}_tau.csv"), tauCsv.ToString());
    }

    private void RejectRun(VisionCalibrationRejectReason reason, string message)
    {
        state = CalibrationState.Rejected;
        _rejectedAt = Time.unscaledTime;
        lastStatus = string.IsNullOrEmpty(message) ? reason.ToString() : message;
        Debug.LogWarning($"[VisionBleCalibrator] Rejected ({reason}): {lastStatus}");
    }

    private void RefreshLabel()
    {
        if (calibrationButtonLabel == null) return;
        calibrationButtonLabel.text = BuildButtonLabel();
        if (calibrationButton != null)
            calibrationButton.interactable = state != CalibrationState.Fitting
                && (state != CalibrationState.Idle && state != CalibrationState.Stale
                    || string.IsNullOrEmpty(FirstReadinessFailure()));
    }

    private string BuildButtonLabel()
    {
        float elapsed = IsRecording ? Time.realtimeSinceStartup - _recordingStarted : 0f;
        switch (state)
        {
            case CalibrationState.RecordingFit:
                return $"Fit {elapsed:F0}/{settings.fitDurationSec:F0}s  n={observationCount} " +
                    $"span {liveBleSpanDeg:F0}°  ±dir {livePositiveDirectionCount}/{liveNegativeDirectionCount}";
            case CalibrationState.RecordingHoldout:
                return $"Holdout {elapsed - settings.fitDurationSec:F0}/{settings.holdoutDurationSec:F0}s — keep swinging";
            case CalibrationState.Fitting: return "Fitting…";
            case CalibrationState.Fitted:
                return $"APPLY? a{_candidateProfile.gain:F2} b{_candidateProfile.bias:+0.0;-0.0;0.0} " +
                    $"τ{_candidateProfile.latency_offset_sec * 1000f:F0}ms σ{_candidateProfile.noise_std_deg:F1} · " +
                    $"holdout {_candidateProfile.holdout_median_abs_identity:F1}→{_candidateProfile.holdout_median_abs_fitted:F1}°";
            case CalibrationState.Rejected: return $"FAILED: {lastStatus}";
            case CalibrationState.Applied: return $"Vision Cal OK  holdout {_activeProfile.holdout_median_abs_fitted:F1}° — VERIFY?";
            case CalibrationState.Verifying:
                return $"SOLO {Time.realtimeSinceStartup - _verifyStarted:F0}/{verifyDurationSec:F0}s  n={_verifyCount}";
            case CalibrationState.Verified:
                return $"OK fit {_activeProfile.holdout_median_abs_fitted:F1}° / solo {_activeProfile.stage2_median_abs_deg:F1}° ({_activeProfile.stage2_ratio:F1}×)";
            case CalibrationState.VerifyPoor:
                return $"SOLO {_activeProfile.stage2_median_abs_deg:F1}° ({_activeProfile.stage2_ratio:F1}×) — framing, not the fit";
            case CalibrationState.Stale: return lastStatus;
            default:
                string readiness = FirstReadinessFailure();
                return string.IsNullOrEmpty(readiness)
                    ? $"Calibrate Vision ({settings.fitDurationSec:F0}s + {settings.holdoutDurationSec:F0}s)"
                    : readiness;
        }
    }

    private string BuildShortStatus()
    {
        if (IsRecording)
            return $"vision cal: {state} n={observationCount} span={liveBleSpanDeg:F0}° " +
                $"p90={liveRateP90DegPerSec:F0}°/s ±={livePositiveDirectionCount}/{liveNegativeDirectionCount}";
        if (state == CalibrationState.Verifying)
            return $"vision cal: SOLO {_verifyCount} scored";
        if (_activeProfile != null)
            return $"vision cal: a={_activeProfile.gain:F3} b={_activeProfile.bias:F1}° " +
                $"τ={_activeProfile.latency_offset_sec * 1000f:F0}ms σ={_activeProfile.noise_std_deg:F1}°";
        return $"vision cal: {state}";
    }

    private string BuildMonitorStatus()
    {
        string live = BuildButtonLabel();
        VisionCalibrationProfile profile = _candidateProfile ?? _activeProfile;
        if (profile == null) return live;

        string summary = $"a={profile.gain:F3}  b={profile.bias:+0.0;-0.0;0.0}°  " +
            $"tau={profile.latency_offset_sec * 1000f:+0;-0;0}ms  sigma={profile.noise_std_deg:F1}°";
        string holdout = $"holdout median {profile.holdout_median_abs_identity:F1}→" +
            $"{profile.holdout_median_abs_fitted:F1}°  p95 {profile.holdout_p95_abs_identity:F1}→" +
            $"{profile.holdout_p95_abs_fitted:F1}°";
        if (!profile.stage2_complete) return $"{live}\n{summary}\n{holdout}";

        return $"{live}\n{summary}\n{holdout}\nsolo median {profile.stage2_median_abs_deg:F1}°  " +
            $"p95 {profile.stage2_p95_abs_deg:F1}°  gap {profile.stage2_max_gap_sec:F1}s";
    }

    private VisionBleSample[] CopyBleChronological()
    {
        var copy = new VisionBleSample[bleSampleCount];
        for (int i = 0; i < bleSampleCount; i++) copy[i] = GetBleLogical(i);
        return copy;
    }

    private VisionBleSample GetBleLogical(int logicalIndex)
    {
        return _bleRing[(_bleHead + logicalIndex) % BleCapacity];
    }

    private bool TryInterpolateBle(float timestamp, out VisionBleSample sample)
    {
        sample = default;
        if (bleSampleCount < 2) return false;
        int lo = 0, hi = bleSampleCount - 1;
        if (timestamp < GetBleLogical(0).Timestamp || timestamp > GetBleLogical(hi).Timestamp)
            return false;
        while (hi - lo > 1)
        {
            int mid = (lo + hi) >> 1;
            if (GetBleLogical(mid).Timestamp <= timestamp) lo = mid; else hi = mid;
        }
        VisionBleSample left = GetBleLogical(lo), right = GetBleLogical(hi);
        float dt = right.Timestamp - left.Timestamp;
        if (dt <= 0f || dt > 0.05f) return false;
        float t = (timestamp - left.Timestamp) / dt;
        sample.Timestamp = timestamp;
        sample.RawDeg = Mathf.LerpUnclamped(left.RawDeg, right.RawDeg, t);
        sample.ModelUnclampedDeg = Mathf.LerpUnclamped(left.ModelUnclampedDeg, right.ModelUnclampedDeg, t);
        sample.ModelClampedDeg = Mathf.LerpUnclamped(left.ModelClampedDeg, right.ModelClampedDeg, t);
        sample.WasClamped = left.WasClamped || right.WasClamped;
        return true;
    }

    private string CalibrationDirectory => Path.Combine(Application.persistentDataPath, "calibration");
    private string ProfilePath => Path.Combine(CalibrationDirectory, "vision_calibration.json");

    private static string ExtractJsonValue(string json, string key)
    {
        if (string.IsNullOrEmpty(json)) return "";
        Match match = Regex.Match(json, $"\\\"{Regex.Escape(key)}\\\"\\s*:\\s*(\\\"[^\\\"]*\\\"|true|false|-?[0-9.]+)",
            RegexOptions.IgnoreCase);
        return match.Success ? match.Groups[1].Value.Trim('"') : "";
    }

    private static string ExtractJsonArray(string json, string key)
    {
        if (string.IsNullOrEmpty(json)) return "";
        Match match = Regex.Match(json, $"\\\"{Regex.Escape(key)}\\\"\\s*:\\s*(\\[[^\\]]*\\])",
            RegexOptions.IgnoreCase | RegexOptions.Singleline);
        return match.Success ? Regex.Replace(match.Groups[1].Value, "\\s+", "") : "";
    }

    private static string Sha256(string value)
    {
        using (SHA256 hash = SHA256.Create())
        {
            byte[] bytes = hash.ComputeHash(Encoding.UTF8.GetBytes(value ?? ""));
            var builder = new StringBuilder(bytes.Length * 2);
            for (int i = 0; i < bytes.Length; i++) builder.Append(bytes[i].ToString("x2"));
            return builder.ToString();
        }
    }

    private static float QuantileSorted(float[] values, int count, float q)
    {
        if (count <= 0) return 0f;
        float position = Mathf.Clamp01(q) * (count - 1);
        int lo = Mathf.FloorToInt(position), hi = Mathf.CeilToInt(position);
        return Mathf.Lerp(values[lo], values[hi], position - lo);
    }

    private static string F(float value) => value.ToString("R", CultureInfo.InvariantCulture);
}
