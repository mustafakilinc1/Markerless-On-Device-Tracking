// ──────────────────────────────────────────────────────────────
// BleTrackingController.cs
// Owns "BLE tracking" as a mode that is independent of visual
// tracking: it starts/stops the BLE data transfer and drives the
// splat hinge straight from the sensor's joint angle, with no
// camera, no CNN detector and no EKF involved.
//
// The two modes are deliberately separate:
//
//   BLE tracking      (this script)      → sensor angle → hinge.
//                                          Needs no camera, no anchor.
//   Vision tracking   (KalmanPoseFusion) → camera → keypoints → EKF.
//                                          Fuses BLE when it is present.
//
// Either may run alone; when both are on, KalmanPoseFusion is the
// authority for the hinge (it already fuses BLE with the visual
// estimate) and this script only keeps the connection alive — see
// the source-priority table in TelemetrySplatAvatarController.
// ──────────────────────────────────────────────────────────────

using UnityEngine;
using UnityEngine.UI;
using TMPro;

/// <summary>
/// Runtime on/off switch for BLE-only arm tracking, driven by a UI button.
///
/// Turning it on connects to the HM-10 (scan → auto-connect) and tells
/// <see cref="TelemetrySplatAvatarController"/> to articulate the model from
/// the incoming joint angle. Turning it off keeps the link connected but stops
/// the angle reaching any consumer (<see cref="HM10BluetoothManager.DataStreamEnabled"/>),
/// so vision-only sessions are pure vision — no BLE in the EKF, labels or calibration.
///
/// Same wiring pattern as <see cref="Tracking.CaptureToggleUI"/>: a serialized
/// Button plus a label that reflects the current state.
/// </summary>
public class BleTrackingController : MonoBehaviour
{
    [Header("References")]
    [Tooltip("BLE manager. Falls back to HM10BluetoothManager.Instance if left empty.")]
    [SerializeField] private HM10BluetoothManager bleManager;

    [Tooltip("Controller that applies the joint angle to the splat hinge. Found automatically if left empty.")]
    [SerializeField] private TelemetrySplatAvatarController telemetryController;

    [Header("Toggle Button")]
    [Tooltip("UI Button that toggles BLE tracking (the BLE Tracking button on the CalibrationCanvas).")]
    [SerializeField] private Button toggleButton;

    [Tooltip("Label on the toggle button — updated to reflect connection state and live angle.")]
    [SerializeField] private TMP_Text toggleButtonLabel;

    [Header("Labels")]
    [SerializeField] private string startLabel = "Start BLE Tracking";
    [SerializeField] private string stopLabel = "Stop BLE Tracking";

    [Header("Behaviour")]
    [Tooltip("Start BLE tracking automatically when the scene loads.")]
    [SerializeField] private bool enableOnStart;

    [Tooltip("Disconnect the sensor when BLE tracking is switched off.\n" +
             "Off (default): the link stays connected but its data is ignored everywhere " +
             "(hinge, EKF fusion, labels, calibration) until BLE tracking is started again.")]
    [SerializeField] private bool disconnectWhenStopped = false;

    [Tooltip("How often the button label refreshes its live readout (seconds).")]
    [SerializeField] private float labelRefreshInterval = 0.25f;

    [Header("State (Read-Only)")]
    [SerializeField] private bool bleTrackingEnabled;

    private float _lastLabelRefresh;
    private bool _subscribedToState;

    // ── Public API ──────────────────────────────────────────

    /// <summary>True while BLE tracking mode is active.</summary>
    public bool BleTrackingEnabled
    {
        get => bleTrackingEnabled;
        set => SetBleTracking(value);
    }

    public void ToggleBleTracking() => SetBleTracking(!bleTrackingEnabled);

    public void SetBleTracking(bool on)
    {
        bleTrackingEnabled = on;

        if (telemetryController != null)
            telemetryController.BleHingeDriveEnabled = on;

        if (bleManager != null)
        {
            // Gate delivery at the source: while stopped, packets may still arrive on a
            // live link but no consumer (hinge, EKF, labels, calibrators) receives them.
            bleManager.DataStreamEnabled = on;
            bleManager.userSelectsDevice = true;

            if (on)
            {
                // Idle: reconnect to the LAST connected device; with none saved (first run) or
                // when it cannot be reached, scan and show the BLE list for the user to pick.
                // Never auto-connects to "the first HM-10 found".
                // Only act when idle — re-scanning while already
                // connecting/connected would tear down a working link.
                if (bleManager.ConnectionState == BLEConnectionState.Disconnected)
                    bleManager.ConnectToLastOrScan();
                else if (bleManager.ConnectionState != BLEConnectionState.Scanning &&
                         bleManager.LinkLimb != LimbRigManager.CurrentLimb)
                    // A link left up (Stop = ignore) belongs to the other limb's module.
                    bleManager.SwitchLimb(LimbRigManager.CurrentLimb, true);
            }
            else if (disconnectWhenStopped)
            {
                // Disconnect() also cancels the pending auto-reconnect, so a
                // deliberate stop stays stopped.
                bleManager.Disconnect();
            }
        }

        Debug.Log($"[BleTracking] BLE tracking → {on} " +
                  $"(state={(bleManager != null ? bleManager.ConnectionState.ToString() : "no manager")})");

        RefreshLabel();
    }

    // ── Lifecycle ───────────────────────────────────────────

    private void Awake()
    {
        if (bleManager == null)
            bleManager = HM10BluetoothManager.Instance != null
                ? HM10BluetoothManager.Instance
                : FindFirstObjectByType<HM10BluetoothManager>();

        ResolveTelemetry();
        LimbRigManager.LimbChanged += OnLimbChanged;
    }

    /// <summary>The active limb's hinge driver (falls back to any in the scene / the serialized one).</summary>
    private void ResolveTelemetry()
    {
        var active = TelemetrySplatAvatarController.Active;
        if (active != null) telemetryController = active;
    }

    /// <summary>
    /// Active limb switched: hand the BLE-drive flag to the new rig and point the single BLE link at the
    /// new limb's module (reconnect only while BLE tracking is on; otherwise just retarget the address).
    /// </summary>
    private void OnLimbChanged(Limb limb)
    {
        var previous = telemetryController;
        ResolveTelemetry();
        if (previous != null && previous != telemetryController) previous.BleHingeDriveEnabled = false;
        if (telemetryController != null) telemetryController.BleHingeDriveEnabled = bleTrackingEnabled;

        if (bleManager == null) bleManager = HM10BluetoothManager.Instance;
        if (bleManager == null) return;
        // Skip the broadcast LimbRigManager sends at startup when nothing changed.
        bool alreadyOnLimb = bleManager.ConnectLimb == limb && bleManager.LinkLimb == limb;
        Debug.Log($"[BleTracking] limb={limb} (BLE tracking {(bleTrackingEnabled ? "on" : "off")}, saved={bleManager.GetSavedAddress(limb)})");
        if (alreadyOnLimb && bleManager.ConnectionState != BLEConnectionState.Disconnected) return;
        bleManager.userSelectsDevice = true;
        bleManager.SwitchLimb(limb, bleTrackingEnabled && !alreadyOnLimb);
    }

    private void Start()
    {
        if (toggleButton != null)
            toggleButton.onClick.AddListener(ToggleBleTracking);

        // Apply the initial state (drive flag + connection + button label).
        SetBleTracking(enableOnStart);
    }

    private void OnDestroy()
    {
        LimbRigManager.LimbChanged -= OnLimbChanged;
        if (toggleButton != null)
            toggleButton.onClick.RemoveListener(ToggleBleTracking);

        if (_subscribedToState && bleManager != null)
        {
            bleManager.OnStateChanged -= OnBleStateChanged;
            bleManager.OnUserSelectionNeeded -= ShowBleCanvas;
        }
    }

    private void Update()
    {
        // The manager is a DontDestroyOnLoad singleton that may come up after
        // this component, so keep looking until it exists.
        if (bleManager == null)
        {
            bleManager = HM10BluetoothManager.Instance;
            if (bleManager == null) return;

            bleManager.DataStreamEnabled = bleTrackingEnabled;
            bleManager.userSelectsDevice = true;

            // A late-arriving manager missed the connect call in SetBleTracking.
            if (bleTrackingEnabled && bleManager.ConnectionState == BLEConnectionState.Disconnected)
                bleManager.ConnectToLastOrScan();
        }

        if (!_subscribedToState)
        {
            bleManager.OnStateChanged += OnBleStateChanged;
            bleManager.OnUserSelectionNeeded += ShowBleCanvas;
            _subscribedToState = true;
        }

        // Only the live angle / state changes while enabled, so refresh lazily.
        if (!bleTrackingEnabled) return;
        if (Time.unscaledTime - _lastLabelRefresh < labelRefreshInterval) return;
        RefreshLabel();
    }

    // ── Internals ───────────────────────────────────────────

    private void OnBleStateChanged(BLEConnectionState _) => RefreshLabel();

    /// <summary>
    /// The user has to pick a device (first run / saved device unreachable): make sure the
    /// BLE canvas, which CalibrationToggleManager hides outside calibration, is visible.
    /// </summary>
    private void ShowBleCanvas()
    {
        GameObject canvas = null;
        var toggle = FindFirstObjectByType<CalibrationToggleManager>(FindObjectsInactive.Include);
        if (toggle != null) canvas = toggle.bleCanvas;
        if (canvas == null)
        {
            var ui = FindFirstObjectByType<BLEConnectionUI>(FindObjectsInactive.Include);
            if (ui != null) canvas = ui.gameObject;
        }
        if (canvas == null)
        {
            Debug.LogWarning("[BleTracking] Pick a BLE device, but no BLE canvas was found to show.");
            return;
        }
        if (!canvas.activeSelf) canvas.SetActive(true);
        Debug.Log("[BleTracking] Pick a BLE device from the BLE canvas list.");
    }

    private void RefreshLabel()
    {
        _lastLabelRefresh = Time.unscaledTime;
        if (toggleButtonLabel == null) return;

        if (!bleTrackingEnabled)
        {
            // Show that the link is still up even though its data is being ignored.
            bool linked = bleManager != null && bleManager.ConnectionState == BLEConnectionState.Ready;
            toggleButtonLabel.text = linked ? $"{startLabel} (connected)" : startLabel;
            return;
        }

        if (bleManager == null)
        {
            toggleButtonLabel.text = $"{stopLabel} (no manager)";
            return;
        }

        // While running, the label doubles as the status readout: it is the only
        // BLE feedback visible once the BLE canvas is hidden after calibration.
        if (bleManager.ConnectionState == BLEConnectionState.Ready &&
            telemetryController != null && telemetryController.HasFreshBleData)
        {
            toggleButtonLabel.text = $"{stopLabel} ({telemetryController.CurrentAngle:F0}°)";
        }
        else
        {
            toggleButtonLabel.text = $"{stopLabel} ({DescribeState(bleManager.ConnectionState)})";
        }
    }

    private static string DescribeState(BLEConnectionState state)
    {
        return state switch
        {
            BLEConnectionState.Disconnected => "disconnected",
            BLEConnectionState.Scanning     => "scanning…",
            BLEConnectionState.Connecting   => "connecting…",
            BLEConnectionState.Connected    => "connected",
            BLEConnectionState.Discovering  => "discovering…",
            BLEConnectionState.Ready        => "no data",
            _ => "unknown",
        };
    }
}
