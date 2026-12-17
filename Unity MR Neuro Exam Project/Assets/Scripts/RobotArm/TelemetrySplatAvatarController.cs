using System;
using UnityEngine;
using UnityEngine.InputSystem;

/// <summary>
/// Telemetry-driven controller that binds incoming Bluetooth 1-DoF joint angle data
/// to both a Gaussian Splat hinge pivot and a virtual avatar's rigged elbow joint.
/// Handles high-fidelity smoothing, calibration offsets, limits, and editor simulation.
///
/// <para><b>Hinge source priority</b> (first match wins, see <see cref="SelectHingeSource"/>):</para>
/// <list type="number">
///   <item>Editor simulation — <c>simulateInEditor</c>, Editor builds only.</item>
///   <item>Vision tracking — <see cref="KalmanPoseFusion.FusedHingeAngle"/>, the EKF's
///         fusion of BLE and the visual estimate. Active only while vision tracking is on.</item>
///   <item>BLE tracking — the raw sensor angle, calibrated here. This is the BLE-only mode:
///         no camera, no detector, no EKF. Enabled by <see cref="BleTrackingController"/>.</item>
///   <item>Nothing — the joint is left where it is.</item>
/// </list>
///
/// Editor shortcuts:
///   Space — toggle simulateInEditor (use simulatedAngle slider)
///   T     — toggle vision tracking on KalmanPoseFusion (if present)
///   B     — toggle BLE tracking on BleTrackingController (if present)
/// </summary>
public class TelemetrySplatAvatarController : MonoBehaviour, ISplatOffsetController
{
    public enum RotationAxis
    {
        PositiveX,
        NegativeX,
        PositiveY,
        NegativeY,
        PositiveZ,
        NegativeZ
    }

    [Header("Joint Targets")]
    [Tooltip("The GameObject acting as the elbow hinge pivot. The Forearm Gaussian Splat should be parented here.")]
    public Transform splatHingeTransform;

    [Tooltip("The rigged Transform representing the avatar's elbow bone.")]
    public Transform avatarElbowTransform;

    [Header("Splat Hinge Mapping")]
    [Tooltip("Local axis for the splat hinge rotation.")]
    public RotationAxis splatHingeAxis = RotationAxis.PositiveX;
    
    [Header("Avatar Elbow Mapping")]
    [Tooltip("Local axis for the avatar's elbow bone rotation.")]
    public RotationAxis avatarElbowAxis = RotationAxis.PositiveX;

    [Header("Telemetry & Calibration")]
    [Tooltip("Additive angle offset in degrees (e.g. if the sensor's zero position is different from the model's zero position).")]
    public float angleOffset = 0f;

    [Tooltip("Multiplier for the incoming angle (e.g. set to -1 to invert rotation direction).")]
    public float angleMultiplier = 1f;

    [Tooltip("Minimum allowable joint angle in degrees.")]
    public float minAngleLimit = -70f;

    [Tooltip("Maximum allowable joint angle in degrees.")]
    public float maxAngleLimit = 90f;

    [Header("Smoothing (Anti-Jitter)")]
    [Tooltip("Exponential smoothing factor. Higher values are faster/more responsive, lower values are smoother but add lag. Set to 0 for instant snap. Applies only to the Simulated source: the BLE hinge is unsmoothed (lead compensation still applies) and vision is smoothed by the One-Euro prefilter in KalmanPoseFusion.")]
    [Range(0f, 50f)]
    public float smoothingFactor = 15f;

    [Header("BLE Tracking (no vision)")]
    [Tooltip("Read-only mirror of BleHingeDriveEnabled — set by BleTrackingController when BLE tracking mode is on.")]
    [SerializeField] private bool bleHingeDriveEnabled;

    [Tooltip("Seconds without a BLE packet before the sensor is considered stale and stops driving the joint.")]
    [SerializeField] private float bleStaleTimeout = 1f;

    [Header("Editor Simulation")]
    [Tooltip("When true, the controller uses the slider below instead of Bluetooth data.\nVisual tracking should be the primary hinge source when BLE is absent.")]
    public bool simulateInEditor = false;

    [Tooltip("Simulated angle to test the joint articulation. Slider range follows Min/Max Angle Limit above.")]
    public float simulatedAngle = 0f;

    [Header("BLE Lead Compensation")]
    [Tooltip("BLE branch only: drive the avatar from the BLE Kalman predictor (BleHingePredictor) " +
             "evaluated bleLeadSec ahead of now, instead of the raw latest sample, so the virtual " +
             "limb is not behind the real one. Off = unchanged behaviour. Smoothing still applies.")]
    public bool bleLeadCompensation = false;
    [Tooltip("How far ahead of now to evaluate the BLE prediction (s).")]
    [Range(0f, 0.15f)] public float bleLeadSec = 0.03f;

    [Header("Diagnostics (Read-Only)")]
    [SerializeField] private float rawSensorAngle = 0f;
    [SerializeField] private float targetCalibratedAngle = 0f;
    [SerializeField] private float currentInterpolatedAngle = 0f;

    public float CurrentAngle => currentInterpolatedAngle;
    public float RawSensorAngle => rawSensorAngle;
    public float LastBleRealtimeTimestamp => _lastBleRealtimeTime;

    // Kept separate from angleOffset because the legacy geometry path still borrows
    // angleOffset as a mechanical convention. A BLE zero trim must not rotate geometry.
    public float BleManualOffsetNudgeDeg { get; set; }
    public BleMappingParams CurrentBleMapping => BleAngleMapping.FromController(this);

    [Header("Manual Calibration Offsets")]
    public Vector3 positionOffset;
    public Vector3 rotationOffset;

    private Vector3 _initialLocalPos;
    private Vector3 _initialLocalRot;

    [Tooltip("Namespaces the saved PlayerPrefs offsets. They are expressed in the hinge " +
             "transform's authored frame, so they only fit the asset and hierarchy they were " +
             "saved against. Change it when the arm geometry changes. Empty = original keys.")]
    [SerializeField] private string calibrationProfile = "";

    // Keys for PlayerPrefs
    private string PrefsRoot => string.IsNullOrEmpty(calibrationProfile)
        ? "MRTrainer.SplatForearm." : $"MRTrainer.SplatForearm.{calibrationProfile}.";
    private string PrefsPosX => PrefsRoot + "PosX";
    private string PrefsPosY => PrefsRoot + "PosY";
    private string PrefsPosZ => PrefsRoot + "PosZ";
    private string PrefsRotX => PrefsRoot + "RotX";
    private string PrefsRotY => PrefsRoot + "RotY";
    private string PrefsRotZ => PrefsRoot + "RotZ";
    private string PrefsSaved => PrefsRoot + "Saved";

    public Vector3 PositionOffset
    {
        get => positionOffset;
        set
        {
            positionOffset = value;
            ApplyOffset();
        }
    }

    public Vector3 RotationOffset
    {
        get => rotationOffset;
        set
        {
            rotationOffset = value;
            ApplyOffset();
        }
    }

    /// <summary>
    /// Rotation delta from the authored zero-angle forearm orientation to the
    /// user-calibrated zero-angle orientation. FK consumers apply this around the
    /// mechanical hinge pivot so their geometry matches <see cref="ApplyJointRotation"/>.
    /// </summary>
    public Quaternion ForearmRotationOffsetDelta
    {
        get
        {
            Quaternion authoredZero = Quaternion.Euler(_initialLocalRot);
            Quaternion calibratedZero = Quaternion.Euler(_initialLocalRot + rotationOffset);
            return calibratedZero * Quaternion.Inverse(authoredZero);
        }
    }

    private static TelemetrySplatAvatarController _active;

    /// <summary>
    /// The rig driver the tracking pipeline is pointed at. Set by <see cref="LimbRigManager"/>;
    /// when unset (single-rig scenes) falls back to the first controller in the scene, which is
    /// exactly what the old FindFirstObjectByType sites returned.
    /// </summary>
    public static TelemetrySplatAvatarController Active
    {
        get
        {
            if (_active == null) _active = FindFirstObjectByType<TelemetrySplatAvatarController>();
            return _active;
        }
        set => _active = value;
    }

    /// <summary>
    /// False while the other limb is being tracked: this controller then ignores BLE, vision and
    /// simulated input and holds its current pose (offsets are still applied). Default true.
    /// </summary>
    public bool IsActiveRig { get; set; } = true;

    private bool isSubscribed = false;
    private KalmanPoseFusion _kalmanFusion;          // Phase 3+5 replacement
    private BleTrackingController _bleTracking;
    private bool _fusionSubscribed;
    private float _lastBleTime = float.NegativeInfinity;
    private float _lastBleRealtimeTime = float.NegativeInfinity;

    /// <summary>
    /// Which input the joint is currently articulated from.
    /// See the priority list in the class summary.
    /// </summary>
    public enum HingeSource
    {
        None,
        Simulated,
        VisionFused,
        Ble
    }

    /// <summary>
    /// Set by <see cref="BleTrackingController"/> when BLE tracking mode is on.
    /// Lets the sensor drive the joint on its own, with no camera or EKF running.
    /// </summary>
    public bool BleHingeDriveEnabled
    {
        get => bleHingeDriveEnabled;
        set
        {
            bleHingeDriveEnabled = value;
            // Stopping BLE tracking makes the last reading stale at once, so nothing
            // that checks HasFreshBleData keeps using it for bleStaleTimeout seconds.
            if (!value) _lastBleTime = float.NegativeInfinity;
        }
    }

    /// <summary>True when a BLE packet arrived within <c>bleStaleTimeout</c> seconds.</summary>
    public bool HasFreshBleData => (Time.time - _lastBleTime) < bleStaleTimeout;

    /// <summary>The source that drove the joint on the last Update.</summary>
    public HingeSource ActiveHingeSource { get; private set; } = HingeSource.None;

    /// <summary>True when vision tracking is running and its fused pose is usable.</summary>
    private bool IsVisionTrackingActive => _kalmanFusion != null && _kalmanFusion.IsTracking;

    /// <summary>Current fused hinge angle from the EKF (BLE + visual).</summary>
    private float FusedHingeAngle => _kalmanFusion != null ? _kalmanFusion.FusedHingeAngle : 0f;

    /// <summary>
    /// Picks the hinge input for this frame. Vision outranks BLE because when both are
    /// running the EKF is already fusing the sensor with the visual estimate; falling
    /// through to raw BLE would discard that fusion.
    /// </summary>
    private HingeSource SelectHingeSource()
    {
        // simulateInEditor only affects Editor builds; on device builds it is always
        // treated as false so real data is used regardless of the Inspector toggle
        // (which may have been left on after testing).
#if UNITY_EDITOR
        if (simulateInEditor) return HingeSource.Simulated;
#endif
        if (IsVisionTrackingActive) return HingeSource.VisionFused;
        if (bleHingeDriveEnabled && HasFreshBleData) return HingeSource.Ble;
        return HingeSource.None;
    }

    private void OnValidate()
    {
        if (maxAngleLimit < minAngleLimit)
        {
            maxAngleLimit = minAngleLimit;
        }
        simulatedAngle = Mathf.Clamp(simulatedAngle, minAngleLimit, maxAngleLimit);
    }

    private void OnEnable()
    {
        TrySubscribe();
        TrySubscribeFusion();
    }

    private void Start()
    {
        // Force simulateInEditor=false on device builds so logs are unambiguous.
        // The serialised Inspector value persists from editor testing; the code guards
        // the simulation path with #if UNITY_EDITOR, but the logged flag still read True.
#if !UNITY_EDITOR
        simulateInEditor = false;
#endif
        TrySubscribe();
        _kalmanFusion = FindFirstObjectByType<KalmanPoseFusion>();
        TrySubscribeFusion();
        _bleTracking  = FindFirstObjectByType<BleTrackingController>();
        if (this.splatHingeTransform == null)
        {
            splatHingeTransform = transform;
        }

        if (splatHingeTransform != null)
        {
            _initialLocalPos = splatHingeTransform.localPosition;
            _initialLocalRot = splatHingeTransform.localEulerAngles;
        }
        LoadCalibration();

        DumpState();
    }

    public void ApplyOffset()
    {
        if (splatHingeTransform != null)
        {
            splatHingeTransform.localPosition = _initialLocalPos + positionOffset;

            // Written unconditionally, including in play mode. When a hinge source is
            // active, Update() overwrites this every frame with the same base rotation
            // composed with the joint angle, so there is no conflict. When no source is
            // active, Update() returns early (ActiveHingeSource == None) and this write
            // is the ONLY thing that applies the offset — which is the case during
            // alignment calibration, before BLE connects.
            splatHingeTransform.localRotation = Quaternion.Euler(_initialLocalRot + rotationOffset);
        }
    }

    public void SaveCalibration()
    {
        PlayerPrefs.SetFloat(PrefsPosX, positionOffset.x);
        PlayerPrefs.SetFloat(PrefsPosY, positionOffset.y);
        PlayerPrefs.SetFloat(PrefsPosZ, positionOffset.z);
        PlayerPrefs.SetFloat(PrefsRotX, rotationOffset.x);
        PlayerPrefs.SetFloat(PrefsRotY, rotationOffset.y);
        PlayerPrefs.SetFloat(PrefsRotZ, rotationOffset.z);
        PlayerPrefs.SetInt(PrefsSaved, 1);
        PlayerPrefs.Save();
        Debug.Log($"[TelemetryCtrlOffset] Saved offsets: pos={positionOffset}, rot={rotationOffset}");
    }

    private void LoadCalibration()
    {
        if (PlayerPrefs.GetInt(PrefsSaved, 0) != 1) return;

        positionOffset = new Vector3(
            PlayerPrefs.GetFloat(PrefsPosX, 0f),
            PlayerPrefs.GetFloat(PrefsPosY, 0f),
            PlayerPrefs.GetFloat(PrefsPosZ, 0f));

        rotationOffset = new Vector3(
            PlayerPrefs.GetFloat(PrefsRotX, 0f),
            PlayerPrefs.GetFloat(PrefsRotY, 0f),
            PlayerPrefs.GetFloat(PrefsRotZ, 0f));

        Debug.Log($"[TelemetryCtrlOffset] Loaded saved offsets: pos={positionOffset}, rot={rotationOffset}");
    }

    public void ResetOffsets()
    {
        positionOffset = Vector3.zero;
        rotationOffset = Vector3.zero;
        ApplyOffset();
        ClearSavedOffsets();
    }

    private void ClearSavedOffsets()
    {
        PlayerPrefs.DeleteKey(PrefsPosX);
        PlayerPrefs.DeleteKey(PrefsPosY);
        PlayerPrefs.DeleteKey(PrefsPosZ);
        PlayerPrefs.DeleteKey(PrefsRotX);
        PlayerPrefs.DeleteKey(PrefsRotY);
        PlayerPrefs.DeleteKey(PrefsRotZ);
        PlayerPrefs.DeleteKey(PrefsSaved);
        PlayerPrefs.Save();
    }

    private void OnDisable()
    {
        Unsubscribe();
        UnsubscribeFusion();
    }

    private void TrySubscribe()
    {
        if (isSubscribed) return;

        if (HM10BluetoothManager.Instance != null)
        {
            HM10BluetoothManager.Instance.OnSensorDataReceived += OnBluetoothDataReceived;
            isSubscribed = true;
            Debug.Log("[SplatAvatarCtrl] Subscribed to HM10BluetoothManager.");
        }
        else
        {
            Debug.Log("[SplatAvatarCtrl] HM10BluetoothManager.Instance is null — no Bluetooth data available.");
        }
    }

    private void Unsubscribe()
    {
        if (!isSubscribed) return;

        if (HM10BluetoothManager.Instance != null)
        {
            HM10BluetoothManager.Instance.OnSensorDataReceived -= OnBluetoothDataReceived;
        }
        isSubscribed = false;
    }

    private void TrySubscribeFusion()
    {
        if (_fusionSubscribed) return;
        if (_kalmanFusion == null)
            _kalmanFusion = FindFirstObjectByType<KalmanPoseFusion>();
        if (_kalmanFusion == null) return;

        _kalmanFusion.OnFusedPoseUpdated += OnFusedPoseUpdated;
        _fusionSubscribed = true;
    }

    private void UnsubscribeFusion()
    {
        if (!_fusionSubscribed) return;
        if (_kalmanFusion != null)
            _kalmanFusion.OnFusedPoseUpdated -= OnFusedPoseUpdated;
        _fusionSubscribed = false;
    }

    private void OnFusedPoseUpdated(Vector3 position, Quaternion rotation, float hingeAngle)
    {
        // KalmanPoseFusion publishes from LateUpdate, after this controller's
        // Update has already run. Apply the new visual angle immediately so the
        // renderer does not display the previous frame's EKF state.
        if (!IsActiveRig || !isActiveAndEnabled || SelectHingeSource() != HingeSource.VisionFused)
            return;

        ActiveHingeSource = HingeSource.VisionFused;
        targetCalibratedAngle = Mathf.Clamp(hingeAngle, minAngleLimit, maxAngleLimit);
        currentInterpolatedAngle = targetCalibratedAngle;
        ApplyJointRotation();
    }

    private void OnBluetoothDataReceived(ArmSensorData data)
    {
        if (!IsActiveRig) return; // the BLE link belongs to the other limb now
        rawSensorAngle = data.flexAngle;
        _lastBleTime = Time.time;
        _lastBleRealtimeTime = HM10BluetoothManager.Instance != null
            ? HM10BluetoothManager.Instance.LastMeasurementRealtime
            : Time.realtimeSinceStartup;
    }

    private void Update()
    {
        if (_kalmanFusion == null)
        {
            _kalmanFusion = FindFirstObjectByType<KalmanPoseFusion>();
            TrySubscribeFusion();
            // PoseFusionFilter removed in Phase 7
        }
        if (_bleTracking == null)
            _bleTracking = FindFirstObjectByType<BleTrackingController>();

        // ── Keyboard shortcuts ────────────────────────────────────
        var kb = Keyboard.current;
        if (kb != null && IsActiveRig)
        {
            if (kb.spaceKey.wasPressedThisFrame)
            {
                simulateInEditor = !simulateInEditor;
                Debug.Log($"[SplatAvatarCtrl] simulateInEditor toggled → {simulateInEditor}");
            }
            if (kb.tKey.wasPressedThisFrame)
            {
                if (_kalmanFusion != null)
                {
                    _kalmanFusion.ToggleVisionTracking();
                    Debug.Log($"[SplatAvatarCtrl] Toggled vision tracking via KalmanPoseFusion.");
                }
                // PoseFusionFilter removed in Phase 7
                else
                {
                    Debug.LogWarning("[SplatAvatarCtrl] No KalmanPoseFusion found in scene — cannot toggle vision tracking.");
                }
            }
            if (kb.bKey.wasPressedThisFrame)
            {
                if (_bleTracking != null)
                    _bleTracking.ToggleBleTracking();
                else
                    Debug.LogWarning("[SplatAvatarCtrl] No BleTrackingController found in scene — cannot toggle BLE tracking.");
            }
        }

        if (!IsActiveRig)
        {
            // Hold the last pose; keep applying offsets so calibration still moves the splat.
            ActiveHingeSource = HingeSource.None;
            ApplyJointRotation();
            return;
        }

        // ── Decide which input drives the joint this frame ────────
        ActiveHingeSource = SelectHingeSource();

        // Every branch below produces a MODEL-space angle, and the sensor→model
        // calibration (× angleMultiplier + angleOffset) is applied exactly once on the
        // path that carries raw BLE:
        //   • VisionFused — calibrated by HingeAngleEstimator before EKF ingestion.
        //   • Ble         — calibrated here, since the EKF is not in the loop at all.
        //   • Simulated   — simulatedAngle is already model space (slider spans the limits).
        // Applying it twice on one path folds the whole range to a point when
        // multiplier = -1, which is exactly the bug this split has to avoid.
        switch (ActiveHingeSource)
        {
            case HingeSource.VisionFused:
                // EKF output is already filtered, so no extra smoothing here.
                // The clamp is retained as a safety rail.
                targetCalibratedAngle = Mathf.Clamp(FusedHingeAngle, minAngleLimit, maxAngleLimit);
                currentInterpolatedAngle = targetCalibratedAngle;
                break;

            case HingeSource.Ble:
                BleMappingParams mapping = CurrentBleMapping;
                targetCalibratedAngle = BleAngleMapping.ToModelSpaceClamped(
                    rawSensorAngle, in mapping);
                if (bleLeadCompensation && BleHingePredictor.Instance != null
                    && BleHingePredictor.Instance.TryPredictAt(
                        Time.realtimeSinceStartup + bleLeadSec, out float leadAngle, out _, out _))
                    targetCalibratedAngle = Mathf.Clamp(leadAngle, minAngleLimit, maxAngleLimit);
                // BLE is deliberately unsmoothed (smoothing added ~75 ms display lag).
                currentInterpolatedAngle = targetCalibratedAngle;
                break;

            case HingeSource.Simulated:
                targetCalibratedAngle = Mathf.Clamp(simulatedAngle, minAngleLimit, maxAngleLimit);
                SmoothTowardTarget();
                break;

            default:
                return;
        }

        // ── Apply rotation ────────────────────────────────────────
        ApplyJointRotation();

        // ── Periodic diagnostics ───────────────────────────────────
        _diagFrame++;
        if (_diagFrame <= 3 || _diagFrame % 60 == 0)
        {
            Vector3 hingeWorldRot = splatHingeTransform != null
                ? splatHingeTransform.rotation.eulerAngles : Vector3.zero;
            Debug.Log($"[SplatAvatarCtrl] Frame #{_diagFrame} | source={ActiveHingeSource} " +
                $"angle={currentInterpolatedAngle:F1}° " +
                $"rawSensor={rawSensorAngle:F1}° " +
                $"fusedHinge={FusedHingeAngle:F1}° " +
                $"visionTracking={IsVisionTrackingActive} " +
                $"bleDrive={bleHingeDriveEnabled} bleFresh={HasFreshBleData} " +
                $"simInEditor={simulateInEditor}" +
                (simulateInEditor ? "(editor-only, inactive on device) " : " ") +
                $"hingeWorldRot=({hingeWorldRot})");
        }
    }

    private void ApplyJointRotation()
    {
        if (splatHingeTransform != null)
        {
            splatHingeTransform.localPosition = _initialLocalPos + positionOffset;
            Quaternion jointRot = BuildRotation(currentInterpolatedAngle, splatHingeAxis);
            splatHingeTransform.localRotation = Quaternion.Euler(_initialLocalRot + rotationOffset) * jointRot;
        }

        if (avatarElbowTransform != null)
            avatarElbowTransform.localRotation = BuildRotation(currentInterpolatedAngle, avatarElbowAxis);
    }

    /// <summary>
    /// Exponential approach toward <c>targetCalibratedAngle</c>. Used only by the Simulated
    /// source; BLE is unsmoothed (lead compensation still applies) and the vision-fused source
    /// is already filtered (One-Euro prefilter in KalmanPoseFusion).
    /// </summary>
    private void SmoothTowardTarget()
    {
        if (smoothingFactor > 0f && Application.isPlaying)
        {
            float t = 1f - Mathf.Exp(-smoothingFactor * Time.deltaTime);
            currentInterpolatedAngle = Mathf.LerpAngle(currentInterpolatedAngle, targetCalibratedAngle, t);
        }
        else
        {
            currentInterpolatedAngle = targetCalibratedAngle;
        }
    }

    private int _diagFrame;

    /// <summary>
    /// Logs the current configuration and runtime state for debugging.
    /// </summary>
    private void DumpState()
    {
        bool hasKalman = _kalmanFusion != null;
        // _fusionFilter removed in Phase 7

        Debug.Log(
            $"[SplatAvatarCtrl] ── State ──\n" +
            $"  simulateInEditor    = {simulateInEditor}\n" +
            $"  KalmanPoseFusion    = {(hasKalman ? "found" : "MISSING")}\n" +
            $"  BleTrackingCtrl     = {(_bleTracking != null ? "found" : "MISSING")}\n" +
            $"  vision tracking     = {IsVisionTrackingActive}\n" +
            $"  BLE hinge drive     = {bleHingeDriveEnabled}\n" +
            $"  splatHingeTransform = {(splatHingeTransform != null ? splatHingeTransform.name : "NULL")}\n" +
            $"  avatarElbowTransform= {(avatarElbowTransform != null ? avatarElbowTransform.name : "NULL")}\n" +
            $"  Bluetooth subscribed= {isSubscribed}\n" +
            $"  angleOffset         = {angleOffset}°, multiplier = {angleMultiplier}\n" +
            $"  limits              = [{minAngleLimit}°, {maxAngleLimit}°]\n" +
            $"  smoothingFactor     = {smoothingFactor}\n" +
            $"\n  Keyboard: [Space] toggle simulateInEditor   [T] toggle vision tracking   [B] toggle BLE tracking");
    }

    /// <summary>
    /// Generates a local rotation Quaternion for a given angle along the specified local axis.
    /// </summary>
    private Quaternion BuildRotation(float angleDegrees, RotationAxis axis)
    {
        switch (axis)
        {
            case RotationAxis.PositiveX: return Quaternion.Euler(angleDegrees, 0f, 0f);
            case RotationAxis.NegativeX: return Quaternion.Euler(-angleDegrees, 0f, 0f);
            case RotationAxis.PositiveY: return Quaternion.Euler(0f, angleDegrees, 0f);
            case RotationAxis.NegativeY: return Quaternion.Euler(0f, -angleDegrees, 0f);
            case RotationAxis.PositiveZ: return Quaternion.Euler(0f, 0f, angleDegrees);
            case RotationAxis.NegativeZ: return Quaternion.Euler(0f, 0f, -angleDegrees);
            default: return Quaternion.identity;
        }
    }
}
