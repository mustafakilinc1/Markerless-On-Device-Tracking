using System;
using System.Globalization;
using System.IO;
using UnityEngine;
using UnityEngine.InputSystem;

/// <summary>
/// Diagnostic-only recorder for measuring how far the vision-driven forearm trails
/// the physical arm. Adds itself to any scene that has a <see cref="KalmanPoseFusion"/>.
///
/// Press the LEFT controller X button (keyboard L in the Editor) with vision tracking
/// on and BLE connected:
///   • the hinge routing switches to <see cref="HingeRoutingMode.SoloVerify"/> — the
///     displayed forearm is driven by vision alone, BLE is recorded as the answer key
///     but not fused (the same routing VisionBleCalibrator's Verify step uses, minus
///     the calibration-profile prerequisite);
///   • a CSV is written to persistentDataPath/lag_logs/lag_yyyyMMdd_HHmmss.csv.
/// Press X again to stop, restore the routing mode that was active before recording
/// and close the file.
///
/// Live A/B switch, so before/after can be compared in one headset session:
///   • LEFT thumbstick click (keyboard J), while recording only: lag fix on/off — the
///     EKF prediction-lead bound loosened from 10° to <see cref="FixedLeadDeg"/>. It is
///     put back to 10° when the recording stops or the recorder is destroyed.
/// The state is written to every CSV row (column lagfix_on).
/// Splat on/off and GPU cost are TrackingPerfProbe's job (InferenceAB), so they are not
/// duplicated here.
///
/// Rows (column "type"):
///   F — one per rendered frame, after the EKF: what the user actually sees.
///   V — one per vision hinge estimate, with its camera capture time.
///   B — one per BLE packet, mapped to model space.
/// All times are Time.realtimeSinceStartup seconds, the clock CameraFrameData and the
/// BLE handlers already share, so the lag is the time shift that best aligns the F
/// trace with the B trace (and the V trace, shifted by capture time, gives the
/// measurement-only error).
/// </summary>
[DefaultExecutionOrder(1000)] // after KalmanPoseFusion.LateUpdate, so F rows are the displayed state
public class VisionLagRecorder : MonoBehaviour
{
    // Loosened prediction-lead bound used while the lag fixes are on. 30° covers
    // ~0.3 s of a 100°/s sweep, i.e. roughly the measured measurement age.
    public const float FixedLeadDeg = 30f;

    private KalmanPoseFusion _fusion;
    private CameraFrameProvider _camera;
    private InputAction _lagFixToggleAction;
    private bool _lagFixOn;
    // Routing in force when recording started, put back on stop. Only restored if
    // this recorder is the one that switched to SoloVerify.
    private HingeRoutingMode _routingBeforeRecording;
    private bool _routingOverridden;
    private HingeAngleEstimator _estimator;
    private TelemetrySplatAvatarController _telemetry;
    private HM10BluetoothManager _ble;

    private InputAction _toggleAction;
    private StreamWriter _writer;
    private string _path;
    private float _lastFlush;
    private int _rows;

    public bool IsRecording => _writer != null;
    public bool LagFixOn => _lagFixOn;
    public string LastPath => _path;
    public float RecordingStartedAt { get; private set; }

    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
    private static void AutoCreate()
    {
        if (FindFirstObjectByType<KalmanPoseFusion>() == null) return;
        if (FindFirstObjectByType<VisionLagRecorder>() != null) return;
        new GameObject("VisionLagRecorder (diagnostic)").AddComponent<VisionLagRecorder>();
    }

    private void Awake()
    {
        _toggleAction = new InputAction("VisionLagToggle", InputActionType.Button,
            "<XRController>{LeftHand}/primaryButton");
        _toggleAction.AddBinding("<Keyboard>/l");
        _toggleAction.performed += _ => Toggle();

        _lagFixToggleAction = new InputAction("LagFixToggle", InputActionType.Button,
            "<XRController>{LeftHand}/thumbstickClicked");
        _lagFixToggleAction.AddBinding("<Keyboard>/j");
        _lagFixToggleAction.performed += _ => ToggleLagFix();
    }

    private void OnEnable()
    {
        _toggleAction.Enable();
        _lagFixToggleAction.Enable();
        LimbRigManager.LimbChanged += OnLimbChanged;
    }

    private void OnLimbChanged(Limb limb) { _telemetry = TelemetrySplatAvatarController.Active; }

    private void OnDisable()
    {
        _toggleAction.Disable();
        _lagFixToggleAction.Disable();
        LimbRigManager.LimbChanged -= OnLimbChanged;
        StopRecording("component disabled");
    }

    private void OnDestroy()
    {
        _toggleAction.Dispose();
        _lagFixToggleAction.Dispose();
        Unsubscribe();
        ResetLagFix();
    }

    public void Toggle()
    {
        if (IsRecording) StopRecording("X pressed");
        else StartRecording();
    }

    public void ToggleLagFix()
    {
        // Only while recording, so the loosened bound can never outlive a test and
        // every period it was on is in a CSV (lagfix_on).
        if (!IsRecording)
        {
            Debug.Log("[VisionLagRecorder] Lag fix toggle ignored — start a recording (X / L) first.");
            return;
        }
        ResolveReferences();
        _lagFixOn = !_lagFixOn;
        if (_fusion != null)
            _fusion.MaxVisualPredictionLeadDeg = _lagFixOn
                ? FixedLeadDeg : ErrorStateEKF.DefaultMaxVisualPredictionLeadDeg;
        Debug.Log($"[VisionLagRecorder] Lag fix {(_lagFixOn ? "ON" : "OFF")}: " +
            $"leadBound={(_fusion != null ? _fusion.MaxVisualPredictionLeadDeg : float.NaN):F0}°");
    }

    /// <summary>Puts the EKF lead bound back to the shipped default.</summary>
    private void ResetLagFix()
    {
        if (!_lagFixOn) return;
        _lagFixOn = false;
        if (_fusion != null)
            _fusion.MaxVisualPredictionLeadDeg = ErrorStateEKF.DefaultMaxVisualPredictionLeadDeg;
        Debug.Log($"[VisionLagRecorder] Lag fix reset: leadBound=" +
            $"{ErrorStateEKF.DefaultMaxVisualPredictionLeadDeg:F0}°");
    }

    private void EnterSoloVerify()
    {
        if (_fusion.RoutingMode == HingeRoutingMode.SoloVerify) return;
        _fusion.SetRoutingMode(HingeRoutingMode.SoloVerify);
        _routingOverridden = true;
    }

    private void StartRecording()
    {
        var calibrator = FindFirstObjectByType<VisionBleCalibrator>();
        if (calibrator != null && calibrator.IsBusy)
        {
            Debug.LogWarning("[VisionLagRecorder] Finish Calibrate Vision before starting lag recording.");
            return;
        }
        ResolveReferences();
        if (_fusion == null)
        {
            Debug.LogWarning("[VisionLagRecorder] No KalmanPoseFusion — cannot record.");
            return;
        }
        if (!_fusion.IsVisionTracking)
            Debug.LogWarning("[VisionLagRecorder] Vision tracking is OFF — F rows will not reflect vision. " +
                "Start vision tracking, then press X again.");

        string dir = Path.Combine(Application.persistentDataPath, "lag_logs");
        Directory.CreateDirectory(dir);
        _path = Path.Combine(dir, $"lag_{DateTime.Now:yyyyMMdd_HHmmss_fff}.csv");
        _writer = new StreamWriter(_path, false);
        _writer.WriteLine("type,t,fused_deg,fused_rate_dps,ble_model_deg,vis_deg,vis_conf,vis_capture_t,routing,vision_on,camera_lag_ms,lagfix_on,utc_ms");
        Tracking.HeadsetSessionLog.RecordArtifact("lag", _path);
        _rows = 0;
        _lastFlush = Time.realtimeSinceStartup;
        RecordingStartedAt = Time.realtimeSinceStartup;

        Subscribe();
        _routingBeforeRecording = _fusion.RoutingMode;
        _routingOverridden = false;
        if (BleReady()) EnterSoloVerify();
        Debug.Log($"[VisionLagRecorder] RECORDING → {_path} " + (BleReady()
            ? "(routing=SoloVerify: vision drives, BLE is answer key)"
            : "(no BLE: vision drives; use the Editor sweeper as truth)"));
    }

    private void StopRecording(string reason)
    {
        if (_writer == null) return;
        Unsubscribe();
        ResetLagFix();
        // Restore only what this recorder changed: if routing has since left
        // SoloVerify (BLE dropped, focus lost), KalmanPoseFusion chose that mode itself.
        if (_routingOverridden && _fusion != null
            && _fusion.RoutingMode == HingeRoutingMode.SoloVerify)
            _fusion.SetRoutingMode(_routingBeforeRecording);
        _routingOverridden = false;
        _writer.Flush();
        _writer.Dispose();
        _writer = null;
        Debug.Log($"[VisionLagRecorder] STOPPED ({reason}) — {_rows} rows in {_path}");
    }

    private bool BleReady()
    {
        var ble = HM10BluetoothManager.Instance;
        return ble != null && ble.IsStreaming;
    }

    private void ResolveReferences()
    {
        if (_fusion == null) _fusion = FindFirstObjectByType<KalmanPoseFusion>();
        if (_estimator == null) _estimator = FindFirstObjectByType<HingeAngleEstimator>();
        if (_telemetry == null) _telemetry = TelemetrySplatAvatarController.Active;
        if (_camera == null) _camera = FindFirstObjectByType<CameraFrameProvider>();
        _ble = HM10BluetoothManager.Instance;
    }

    private void Subscribe()
    {
        if (_estimator != null) _estimator.OnHingeAngleEstimated += OnVision;
        if (_ble != null) _ble.OnSensorDataReceived += OnBle;
    }

    private void Unsubscribe()
    {
        if (_estimator != null) _estimator.OnHingeAngleEstimated -= OnVision;
        if (_ble != null) _ble.OnSensorDataReceived -= OnBle;
    }

    private void LateUpdate()
    {
        if (_writer == null || _fusion == null) return;

        // Toggling vision tracking or a focus loss puts routing back to
        // BleAuthoritative; keep the test in solo mode for its whole duration. Only
        // with BLE connected: without it KalmanPoseFusion resets SoloVerify every frame
        // (and vision drives the hinge anyway), so re-asserting would just log a routing
        // change per frame.
        if (BleReady()) EnterSoloVerify();

        Write('F', _fusion.FusedHingeAngle, _fusion.FusedHingeVelocity,
            float.NaN, float.NaN, float.NaN, float.NaN);

        float now = Time.realtimeSinceStartup;
        if (now - _lastFlush > 1f)
        {
            _writer.Flush();
            _lastFlush = now;
        }
    }

    private void OnVision(float angleDeg, float conf, float captureTimestamp)
    {
        if (_writer == null) return;
        Write('V', float.NaN, float.NaN, float.NaN, angleDeg, conf, captureTimestamp);
    }

    private void OnBle(ArmSensorData data)
    {
        if (_writer == null) return;
        BleMappingParams mapping = BleAngleMapping.FromController(_telemetry);
        BleAngleMapping.ToModelSpace(data.flexAngle, in mapping, out _, out float model);
        Write('B', float.NaN, float.NaN, model, float.NaN, float.NaN, float.NaN);
    }

    private void Write(char type, float fused, float fusedRate, float ble,
        float vis, float visConf, float visCapture)
    {
        var c = CultureInfo.InvariantCulture;
        _writer.Write(type); _writer.Write(',');
        _writer.Write(Time.realtimeSinceStartup.ToString("F4", c)); _writer.Write(',');
        _writer.Write(fused.ToString("F2", c)); _writer.Write(',');
        _writer.Write(fusedRate.ToString("F1", c)); _writer.Write(',');
        _writer.Write(ble.ToString("F2", c)); _writer.Write(',');
        _writer.Write(vis.ToString("F2", c)); _writer.Write(',');
        _writer.Write(visConf.ToString("F3", c)); _writer.Write(',');
        _writer.Write(visCapture.ToString("F4", c)); _writer.Write(',');
        _writer.Write(_fusion.RoutingMode); _writer.Write(',');
        _writer.Write(_fusion.IsVisionTracking ? '1' : '0'); _writer.Write(',');
        // Sensor capture -> Unity, from CameraFrameProvider (NaN when unavailable).
        _writer.Write((_camera != null ? _camera.LastCameraLagMs : float.NaN).ToString("F1", c)); _writer.Write(',');
        _writer.Write(_lagFixOn ? '1' : '0'); _writer.Write(',');
        // Wall-clock time, for aligning with the Editor's SimulatedAngleSweeper log
        // when the headset films the arm on a monitor (different machine, different
        // realtime clock).
        _writer.WriteLine(DateTimeOffset.UtcNow.ToUnixTimeMilliseconds().ToString(c));
        _rows++;
    }
}
