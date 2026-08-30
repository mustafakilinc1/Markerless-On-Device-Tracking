// ──────────────────────────────────────────────────────────────
// HM10BluetoothManager.cs
// C# manager for BLE communication with an HM-10 module on
// Quest 3 (Android).  Delegates low-level BLE operations to the
// Java helper class BLEBridge.java via UnitySendMessage.
//
// Migrated from BluetoothView.swift (BluetoothManager class).
//
// DATA RATE NOTE (2026-04):
//   The peripheral now sends at 1 kHz (matching HM-10 capture
//   rate).  The Java BLEBridge buffers notifications and flushes
//   the latest value to Unity at ~60 Hz via the format:
//       "hexEncodedValue|packetCount"
//   This class strips the pipe-delimited metadata, passes the
//   hex payload to ArmSensorData.TryParse, and exposes throughput
//   statistics for debugging.
//
// DATA FORMAT NOTE (2026-05):
//   The robot firmware now sends binary-framed joint angle data:
//     [0xA5][0x5A][float32 little-endian IEEE-754]  (6 bytes)
//   The Java bridge hex-encodes raw bytes (e.g. "A55A0000A041")
//   because UnitySendMessage only accepts strings.
//   ArmSensorData.TryParseHex handles the decoding.
// ──────────────────────────────────────────────────────────────

using System;
using System.Collections;
using System.Collections.Generic;
using UnityEngine;

// ── Connection State Enum ───────────────────────────────────────
/// <summary>Mirrors the Swift BLEConnectionState.</summary>
public enum BLEConnectionState
{
    Disconnected,
    Scanning,
    Connecting,
    Connected,
    Discovering,
    Ready
}

/// <summary>
/// Singleton manager for HM-10 BLE communication on Android/Quest 3.
///
/// <para><b>Architecture:</b> All Android BLE calls (scan, GATT,
/// notifications) are performed by the Java helper
/// <c>BLEBridge.java</c> in
/// <c>Assets/Plugins/Android/</c>.  The bridge calls back via
/// <c>UnitySendMessage</c>, which invokes methods on this
/// MonoBehaviour by name.</para>
///
/// <para><b>1 kHz buffering:</b> The Java bridge buffers incoming
/// notifications and forwards only the latest value at ~60 Hz.
/// Each message arrives as <c>"hexPayload|totalPacketCount"</c>.
/// This class separates the two, passes the hex payload to
/// <see cref="ArmSensorData.TryParse"/> (which decodes the
/// binary A5 5A frame), and exposes <see cref="BlePacketsReceived"/> /
/// <see cref="BleDataRateHz"/> for diagnostics.</para>
///
/// <para><b>In-Editor:</b> BLE calls are no-ops.  You can test the
/// data pipeline by calling
/// <c>SimulateDataReceived("A55A0000A041")</c> from a test
/// script (or legacy CSV: "45.2").</para>
/// </summary>
public class HM10BluetoothManager : MonoBehaviour
{
    // ── Singleton ───────────────────────────────────────────────

    public static HM10BluetoothManager Instance { get; private set; }

    // ── Inspector Settings ──────────────────────────────────────

    [Header("Auto-Connect")]
    [Tooltip("Automatically connect to the first HM-10 device found.")]
    public bool autoConnect = true;

    [Tooltip("Scan as soon as BLE initialises. Turn OFF to leave the radio idle until " +
             "something calls StartScan() — that is how BleTrackingController makes the " +
             "BLE Tracking button the actual start of the data transfer.")]
    public bool scanOnStart = true;

    [Tooltip("Seconds to wait before auto-reconnecting after a drop.")]
    public float reconnectDelay = 3f;

    // ── Events ──────────────────────────────────────────────────

    /// <summary>Fired on the main thread with each parsed packet.</summary>
    public event Action<ArmSensorData> OnSensorDataReceived;

    /// <summary>Fired when the connection state changes.</summary>
    public event Action<BLEConnectionState> OnStateChanged;

    /// <summary>Human-readable log line (for an optional debug UI).</summary>
    public event Action<string> OnLog;

    // ── Public State ────────────────────────────────────────────

    public BLEConnectionState ConnectionState { get; private set; }
        = BLEConnectionState.Disconnected;

    /// <summary>Most recent parsed sensor data (null until first packet).</summary>
    public ArmSensorData? LatestSensorData { get; private set; }

    /// <summary>Devices found during the most recent scan.</summary>
    public List<(string name, string address)> DiscoveredDevices { get; }
        = new List<(string, string)>();

    // ── Data-rate diagnostics ───────────────────────────────────

    /// <summary>
    /// Total BLE notifications received by the Java bridge since the
    /// last connection.  Updated every time a flush message arrives.
    /// At 1 kHz this will increment by ~16 per Unity frame.
    /// </summary>
    public int BlePacketsReceived { get; private set; }

    /// <summary>
    /// Estimated BLE notification rate in Hz, computed from successive
    /// flush messages.  Should read ~1000 when the peripheral is
    /// streaming at 1 kHz.
    /// </summary>
    public float BleDataRateHz { get; private set; }

    // ── Private ─────────────────────────────────────────────────

#if UNITY_ANDROID && !UNITY_EDITOR
    private AndroidJavaObject _bridge;
#endif

    private Coroutine _reconnectCo;

    // Data-rate tracking
    private int   _prevPacketCount;
    private float _rateCalcTimer;
    private const float RateCalcInterval = 1f; // recalculate every 1 s

    // ── Lifecycle ───────────────────────────────────────────────

    void Awake()
    {
        if (Instance != null && Instance != this)
        {
            Destroy(gameObject);
            return;
        }
        Instance = this;
        DontDestroyOnLoad(gameObject);
    }

    void Start()
    {
        Initialize();
    }

    void Update()
    {
        // Periodically compute the effective BLE data rate
        if (ConnectionState != BLEConnectionState.Ready)
            return;

        _rateCalcTimer += Time.unscaledDeltaTime;
        if (_rateCalcTimer >= RateCalcInterval)
        {
            int delta = BlePacketsReceived - _prevPacketCount;
            BleDataRateHz = delta / _rateCalcTimer;
            _prevPacketCount = BlePacketsReceived;
            _rateCalcTimer = 0f;
        }
    }

    void OnDestroy()
    {
        CancelReconnect();
#if UNITY_ANDROID && !UNITY_EDITOR
        _bridge?.Call("disconnect");
        _bridge?.Dispose();
        _bridge = null;
#endif
        if (Instance == this) Instance = null;
    }

    // ── Initialization ──────────────────────────────────────────

    /// <summary>
    /// Request Android BLE permissions and initialize the Java bridge.
    /// Called automatically in <see cref="Start"/>.
    /// </summary>
    public void Initialize()
    {
#if UNITY_ANDROID && !UNITY_EDITOR
        RequestPermissions();

        // Obtain the Java singleton and hand it this GameObject's
        // name so it can call back via UnitySendMessage.
        using (var bridgeClass = new AndroidJavaClass("BLEBridge"))
        {
            _bridge = bridgeClass.CallStatic<AndroidJavaObject>("getInstance");
        }
        _bridge.Call("initialize", gameObject.name);
#else
        Log("[Editor] BLE unavailable — use SimulateDataReceived() for testing.");
#endif
    }

    private void RequestPermissions()
    {
#if UNITY_ANDROID && !UNITY_EDITOR
        string[] perms =
        {
            "android.permission.BLUETOOTH_SCAN",
            "android.permission.BLUETOOTH_CONNECT",
            "android.permission.ACCESS_FINE_LOCATION"
        };
        foreach (string p in perms)
        {
            if (!UnityEngine.Android.Permission.HasUserAuthorizedPermission(p))
                UnityEngine.Android.Permission.RequestUserPermission(p);
        }
#endif
    }

    // ── Public API ──────────────────────────────────────────────

    /// <summary>Start a BLE scan filtered to the HM-10 FFE0 service.</summary>
    public void StartScan()
    {
        DiscoveredDevices.Clear();
        SetState(BLEConnectionState.Scanning);
#if UNITY_ANDROID && !UNITY_EDITOR
        _bridge?.Call("startScan");
#endif
        Log("Scanning for HM-10 devices…");
    }

    /// <summary>Stop any in-progress BLE scan.</summary>
    public void StopScan()
    {
#if UNITY_ANDROID && !UNITY_EDITOR
        _bridge?.Call("stopScan");
#endif
        if (ConnectionState == BLEConnectionState.Scanning)
            SetState(BLEConnectionState.Disconnected);
        Log("Scan stopped.");
    }

    /// <summary>Connect to a device by its MAC address.</summary>
    public void ConnectToDevice(string address)
    {
        SetState(BLEConnectionState.Connecting);
#if UNITY_ANDROID && !UNITY_EDITOR
        _bridge?.Call("connectToDevice", address);
#endif
        Log($"Connecting to {address}…");
    }

    /// <summary>Disconnect and cancel auto-reconnect.</summary>
    public void Disconnect()
    {
        CancelReconnect();
#if UNITY_ANDROID && !UNITY_EDITOR
        _bridge?.Call("disconnect");
#endif
        SetState(BLEConnectionState.Disconnected);
        LatestSensorData = null;
        BlePacketsReceived = 0;
        BleDataRateHz = 0f;
        Log("Disconnected (manual).");
    }

    /// <summary>Write a UTF-8 string to the HM-10 TX characteristic.</summary>
    public void SendData(string data)
    {
#if UNITY_ANDROID && !UNITY_EDITOR
        _bridge?.Call("sendData", data);
#endif
    }

    /// <summary>
    /// Inject a fake CSV string for editor testing.  Fires
    /// <see cref="OnSensorDataReceived"/> exactly as real BLE data would.
    /// Accepts either raw value ("45.2") or piped format ("45.2|1234").
    /// </summary>
    public void SimulateDataReceived(string csv)
    {
        OnDataReceived(csv);
    }

    // ════════════════════════════════════════════════════════════
    // UnitySendMessage callbacks — called from BLEBridge.java
    // Method names MUST match the Java send() calls exactly.
    // ════════════════════════════════════════════════════════════

    // ReSharper disable UnusedMember.Local  (called via reflection)

    void OnBLEInitialized(string result)
    {
        bool ok = result == "true";
        Log($"BLE initialized: {(ok ? "✅" : "❌")}");
        if (ok && autoConnect && scanOnStart)
            StartScan();
        else if (ok)
            Log("Idle — waiting for StartScan() (scanOnStart is off).");
    }

    void OnDeviceFound(string payload)
    {
        // payload = "DeviceName|AA:BB:CC:DD:EE:FF"
        string[] parts = payload.Split('|');
        if (parts.Length < 2) return;

        string devName = parts[0];
        string address = parts[1];

        // De-duplicate
        if (DiscoveredDevices.Exists(d => d.address == address))
            return;

        DiscoveredDevices.Add((devName, address));
        Log($"Found: {devName} [{address}]");

        if (autoConnect && ConnectionState == BLEConnectionState.Scanning)
            ConnectToDevice(address);
    }

    void OnScanStarted(string _) => SetState(BLEConnectionState.Scanning);

    void OnScanFailed(string code)
    {
        Log($"❌ Scan failed (error {code})");
        SetState(BLEConnectionState.Disconnected);
    }

    void OnConnecting(string _) => SetState(BLEConnectionState.Connecting);

    void OnConnected(string _)
    {
        SetState(BLEConnectionState.Connected);
        Log("Connected — discovering services…");
    }

    void OnDisconnected(string _)
    {
        SetState(BLEConnectionState.Disconnected);
        LatestSensorData = null;
        BlePacketsReceived = 0;
        BleDataRateHz = 0f;
        Log("Disconnected.");
        ScheduleReconnect();
    }

    void OnReady(string _)
    {
        // Reset rate-tracking state for the new session
        BlePacketsReceived = 0;
        BleDataRateHz = 0f;
        _prevPacketCount = 0;
        _rateCalcTimer = 0f;

        SetState(BLEConnectionState.Ready);
        Log("✅ Ready — receiving sensor data (1 kHz stream, ~60 Hz flush).");
    }

    /// <summary>
    /// Handles data from the Java bridge.
    /// <para>
    /// The bridge sends buffered data in the format:
    ///   <c>"hexPayload|totalPacketCount"</c>
    /// where hexPayload is the hex-encoded raw BLE bytes (e.g.
    /// "A55A0000A041" for a binary frame with a 20.0° angle)
    /// and totalPacketCount is the cumulative count of BLE
    /// notifications received by the bridge since connection.
    /// </para>
    /// <para>
    /// Legacy format (ASCII CSV, no pipe) is still supported
    /// for backward compatibility and editor testing.
    /// </para>
    /// </summary>
    void OnDataReceived(string payload)
    {
        string sensorCsv;

        // Split on pipe — the bridge appends "|packetCount"
        int pipeIndex = payload.LastIndexOf('|');
        if (pipeIndex > 0 && pipeIndex < payload.Length - 1)
        {
            sensorCsv = payload.Substring(0, pipeIndex);
            string countStr = payload.Substring(pipeIndex + 1);
            if (int.TryParse(countStr, out int count))
            {
                BlePacketsReceived = count;
            }
        }
        else
        {
            // Legacy / editor: no pipe delimiter
            sensorCsv = payload;
        }

        bool parsed = ArmSensorData.TryParse(sensorCsv, out ArmSensorData data);

        // Raw-payload diagnostics: nothing previously logged the actual bytes or
        // the decoded value, so a mis-framed / mis-scaled sensor stream was
        // undiagnosable after the fact (see 2026-07-23 session: every auto-label
        // recorded 0° with no record of what the sensor truly sent). Throttled to
        // ~2 Hz after the first 10 packets so the 1 kHz stream doesn't flood logcat.
        _dataLogCounter++;
        if (_dataLogCounter <= 10 || _dataLogCounter % 30 == 0)
        {
            if (parsed)
                Log($"RX #{_dataLogCounter} hex=\"{sensorCsv}\" (len={sensorCsv.Length}) → flex={data.flexAngle:F2}° force={data.force:F2} vel={data.velocity:F2} | pkts={BlePacketsReceived}");
            else
                Log($"RX #{_dataLogCounter} hex=\"{sensorCsv}\" (len={sensorCsv.Length}) → UNPARSEABLE | pkts={BlePacketsReceived}");
        }

        if (parsed)
        {
            LatestSensorData = data;
            OnSensorDataReceived?.Invoke(data);
        }
        else if (!(_dataLogCounter <= 10 || _dataLogCounter % 30 == 0))
        {
            // Ensure unparseable frames are always visible even when the
            // throttle above would otherwise skip them.
            Log($"Unparseable: \"{sensorCsv}\" (len={sensorCsv.Length})");
        }
    }

    private int _dataLogCounter;

    void OnError(string msg) => Log($"❌ {msg}");

    // ReSharper restore UnusedMember.Local

    // ── Internal helpers ────────────────────────────────────────

    private void SetState(BLEConnectionState next)
    {
        if (ConnectionState == next) return;
        ConnectionState = next;
        OnStateChanged?.Invoke(next);
    }

    private void Log(string msg)
    {
        Debug.Log($"[BLE] {msg}");
        OnLog?.Invoke(msg);
    }

    // ── Auto-reconnect ──────────────────────────────────────────

    private void ScheduleReconnect()
    {
        CancelReconnect();
        _reconnectCo = StartCoroutine(ReconnectRoutine());
    }

    private void CancelReconnect()
    {
        if (_reconnectCo != null)
        {
            StopCoroutine(_reconnectCo);
            _reconnectCo = null;
        }
    }

    private IEnumerator ReconnectRoutine()
    {
        Log($"Auto-reconnect in {reconnectDelay:F0}s…");
        yield return new WaitForSeconds(reconnectDelay);
        StartScan();
    }
}
