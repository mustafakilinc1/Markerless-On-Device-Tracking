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
/// the incoming joint angle. Turning it off stops the stream again, so a
/// vision-only or fully idle session pays nothing for the radio.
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
             "Leave on so 'stop' really stops the data transfer; turn off to keep the link warm " +
             "and only gate whether the angle drives the model.")]
    [SerializeField] private bool disconnectOnStop = true;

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
            if (on)
            {
                // Only kick off a scan when idle — re-scanning while already
                // connecting/connected would tear down a working link.
                if (bleManager.ConnectionState == BLEConnectionState.Disconnected)
                    bleManager.StartScan();
            }
            else if (disconnectOnStop)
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

        if (telemetryController == null)
            telemetryController = FindFirstObjectByType<TelemetrySplatAvatarController>();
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
        if (toggleButton != null)
            toggleButton.onClick.RemoveListener(ToggleBleTracking);

        if (_subscribedToState && bleManager != null)
            bleManager.OnStateChanged -= OnBleStateChanged;
    }

    private void Update()
    {
        // The manager is a DontDestroyOnLoad singleton that may come up after
        // this component, so keep looking until it exists.
        if (bleManager == null)
        {
            bleManager = HM10BluetoothManager.Instance;
            if (bleManager == null) return;

            // A late-arriving manager missed the connect call in SetBleTracking.
            if (bleTrackingEnabled && bleManager.ConnectionState == BLEConnectionState.Disconnected)
                bleManager.StartScan();
        }

        if (!_subscribedToState)
        {
            bleManager.OnStateChanged += OnBleStateChanged;
            _subscribedToState = true;
        }

        // Only the live angle / state changes while enabled, so refresh lazily.
        if (!bleTrackingEnabled) return;
        if (Time.unscaledTime - _lastLabelRefresh < labelRefreshInterval) return;
        RefreshLabel();
    }

    // ── Internals ───────────────────────────────────────────

    private void OnBleStateChanged(BLEConnectionState _) => RefreshLabel();

    private void RefreshLabel()
    {
        _lastLabelRefresh = Time.unscaledTime;
        if (toggleButtonLabel == null) return;

        if (!bleTrackingEnabled)
        {
            toggleButtonLabel.text = startLabel;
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
