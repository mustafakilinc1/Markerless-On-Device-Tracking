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

    [Tooltip("Give up on a connection attempt that has not reached Ready after this many seconds.")]
    public float connectTimeout = 20f;

    [Tooltip("Automatic direct reconnects to the last device after an unexpected drop, before " +
             "falling back to a scan the user picks from.")]
    public int maxAutoReconnects = 3;

    /// <summary>
    /// Set by <see cref="BleTrackingController"/> (runtime, not serialized). When true the manager
    /// never connects to "the first device found": it connects only to the saved last address or to
    /// a device the user picks, and falls back to a user-driven scan when the saved one is
    /// unreachable. Scenes without that controller keep the old scan-and-auto-connect behaviour.
    /// </summary>
    [NonSerialized] public bool userSelectsDevice;

    /// <summary>PlayerPrefs key holding the ARM module's address (the last arm device that reached Ready).
    /// Unchanged from the single-limb app so an already-saved arm module survives.</summary>
    public const string LastAddressPrefKey = "HM10.LastConnectedAddress";

    /// <summary>PlayerPrefs key holding the LEG module's address.</summary>
    public const string LegAddressPrefKey = "HM10.LastConnectedAddress.Leg";

    public static string PrefKeyFor(Limb limb) => limb == Limb.Leg ? LegAddressPrefKey : LastAddressPrefKey;

    /// <summary>Saved HM-10 address for a limb ("" if none).</summary>
    public string GetSavedAddress(Limb limb) => PlayerPrefs.GetString(PrefKeyFor(limb), "");

    /// <summary>Save (or, with null/empty, clear) the HM-10 address for a limb.</summary>
    public void SetSavedAddress(Limb limb, string address)
    {
        if (string.IsNullOrEmpty(address)) PlayerPrefs.DeleteKey(PrefKeyFor(limb));
        else PlayerPrefs.SetString(PrefKeyFor(limb), address);
        PlayerPrefs.Save();
        Log($"limb={limb} saved address {(string.IsNullOrEmpty(address) ? "(cleared)" : address)}");
        OnSavedAddressChanged?.Invoke(limb);
    }

    public void ClearSavedAddress(Limb limb) => SetSavedAddress(limb, "");

    /// <summary>Raised when a limb's saved address changes (assign, forget, or saved on Ready).</summary>
    public event Action<Limb> OnSavedAddressChanged;

    /// <summary>The limb the current / latest connection attempt is FOR. Before any attempt it is the
    /// active limb (LimbRigManager.CurrentLimb; Arm in single-limb scenes). Saved-address lookups for
    /// the auto-reconnect logic and the address saved on Ready both use this, never the live active limb.</summary>
    public Limb ConnectLimb => _connectLimbSet ? _connectLimb : LimbRigManager.CurrentLimb;

    /// <summary>Address saved for <see cref="ConnectLimb"/> ("" if none). Kept for older callers.</summary>
    public string LastAddress => GetSavedAddress(ConnectLimb);

    /// <summary>Forget the saved address of <see cref="ConnectLimb"/>.</summary>
    public void ClearLastAddress() => ClearSavedAddress(ConnectLimb);

    /// <summary>Limb the live link (or in-flight attempt) belongs to; only meaningful when state is
    /// Connecting or later.</summary>
    public Limb LinkLimb => _pendingLimb;

    /// <summary>Raised when the user has to pick a device from the BLE list (first run, or the
    /// saved device could not be reached). A scan is already running when this fires.</summary>
    public event Action OnUserSelectionNeeded;

    // ── Events ──────────────────────────────────────────────────

    /// <summary>Fired on the main thread with each parsed packet.</summary>
    public event Action<ArmSensorData> OnSensorDataReceived;

    /// <summary>Every parsed packet, regardless of <see cref="DataStreamEnabled"/>. Calibration use only.</summary>
    public event Action<ArmSensorData> OnRawSensorDataReceived;

    /// <summary>Arrival/jitter/loss statistics of the angle stream (see BleTimingStats).</summary>
    public BleTimingStats Timing { get; } = new BleTimingStats();
    /// <summary>Time.realtimeSinceStartup when the latest packet reached the main thread.</summary>
    public float LastArrivalRealtime { get; private set; } = float.NegativeInfinity;
    /// <summary>Best estimate of when the latest angle was MEASURED, on the
    /// Time.realtimeSinceStartup clock: device clock + min offset for timestamped (A5 5B)
    /// packets, the arrival time for legacy ones. Use this, not the handler time, to
    /// timestamp BLE angles.</summary>
    public float LastMeasurementRealtime { get; private set; } = float.NegativeInfinity;
    private float _lastTimingLog;

    /// <summary>Fired when the connection state changes.</summary>
    public event Action<BLEConnectionState> OnStateChanged;

    /// <summary>Human-readable log line (for an optional debug UI).</summary>
    public event Action<string> OnLog;

    // ── Public State ────────────────────────────────────────────

    public BLEConnectionState ConnectionState { get; private set; }
        = BLEConnectionState.Disconnected;

    /// <summary>Most recent parsed sensor data (null until first packet).
    /// Updated even while <see cref="DataStreamEnabled"/> is off, for status readouts only.</summary>
    public ArmSensorData? LatestSensorData { get; private set; }

    /// <summary>
    /// When false the link stays connected (packets still arrive, are timed and logged)
    /// but <see cref="OnSensorDataReceived"/> is NOT raised, so no tracking, fusion,
    /// calibration or labeling code takes the angle into account. Owned by
    /// <see cref="BleTrackingController"/> ("Stop BLE Tracking"); defaults to true so
    /// scenes without that controller behave as before.
    /// </summary>
    public bool DataStreamEnabled { get; set; } = true;

    /// <summary>Connected AND the angle is being delivered to consumers.
    /// Use this, not <c>ConnectionState == Ready</c>, to decide whether BLE counts.</summary>
    public bool IsStreaming => ConnectionState == BLEConnectionState.Ready && DataStreamEnabled;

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
    private Coroutine _watchdogCo;
    private string _pendingAddress;      // device of the current/last connect attempt
    private Limb _pendingLimb;           // limb that attempt is FOR (address is saved to this one on Ready)
    private Limb _connectLimb;
    private bool _connectLimbSet;
    private bool _awaitingOldDisconnect; // intentional limb-switch disconnect: OnDisconnected still expected
    private bool _switching;             // between a limb-switch disconnect and the new link's Ready
    private Coroutine _switchCo;
    private bool _userDisconnected;      // user pressed Disconnect: no auto-reconnect until they pick
    private int _reconnectAttempts;      // direct auto-reconnects since the last Ready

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
    public void ConnectToDevice(string address) => ConnectToDevice(address, ConnectLimb);

    /// <summary>Connect to a device on behalf of a limb; the address is saved for THAT limb on Ready.</summary>
    public void ConnectToDevice(string address, Limb limb)
    {
        // A user pick: cancels any pending auto-reconnect and re-arms auto-reconnect for drops.
        CancelReconnect();
        _userDisconnected = false;
        _reconnectAttempts = 0;
        _connectLimb = limb; _connectLimbSet = true;
        ConnectInternal(address, limb);
    }

    /// <summary>
    /// Connect straight to the last successfully connected device. With no saved address
    /// (first run) it starts a scan instead and raises <see cref="OnUserSelectionNeeded"/> so
    /// the BLE list can be shown. Never auto-connects to an arbitrary scan result.
    /// </summary>
    /// <returns>True if a direct connection attempt was started.</returns>
    public bool ConnectToLastOrScan() => ConnectForLimb(LimbRigManager.CurrentLimb);

    /// <summary>
    /// <see cref="ConnectToLastOrScan"/> for a specific limb: connects to that limb's saved address;
    /// with none saved (or later unreachable) it scans and raises <see cref="OnUserSelectionNeeded"/>
    /// so the user picks. Does not disconnect an existing link: use <see cref="SwitchLimb"/> for that.
    /// </summary>
    public bool ConnectForLimb(Limb limb)
    {
        CancelReconnect();
        _userDisconnected = false;
        _reconnectAttempts = 0;
        _connectLimb = limb; _connectLimbSet = true;
        string last = GetSavedAddress(limb);
        if (!string.IsNullOrEmpty(last))
        {
            Log($"limb={limb} connect {last}");
            ConnectInternal(last, limb);
            return true;
        }
        Log($"limb={limb} no saved device - pick one from the BLE list.");
        StartScanForUser();
        return false;
    }

    /// <summary>
    /// The active limb changed. Always retargets which saved address the next connect / auto-reconnect
    /// uses. With <paramref name="reconnect"/> it also drops the current link on purpose (no
    /// "unexpected drop" retry of the old module, stale sample cleared, data from the old link
    /// ignored) and connects to the new limb's saved device, or scans for the user to pick.
    /// </summary>
    public void SwitchLimb(Limb limb, bool reconnect)
    {
        _connectLimb = limb; _connectLimbSet = true;
        if (!reconnect) { Log($"limb={limb} selected (BLE idle, next start uses {Short(GetSavedAddress(limb))})"); return; }
        if (_switchCo != null) StopCoroutine(_switchCo);
        _switchCo = StartCoroutine(SwitchLimbRoutine(limb));
    }

    private IEnumerator SwitchLimbRoutine(Limb limb)
    {
        _switching = true;
        bool hadLink = ConnectionState != BLEConnectionState.Disconnected && ConnectionState != BLEConnectionState.Scanning;
        Log($"limb={limb} switching: dropping {_pendingLimb} link (intentional)");
        _userDisconnected = true;          // keeps the async OnDisconnected from retrying the old module
        CancelReconnect();
        CancelWatchdog();
        _awaitingOldDisconnect = hadLink;
#if UNITY_ANDROID && !UNITY_EDITOR
        if (ConnectionState == BLEConnectionState.Scanning) _bridge?.Call("stopScan");
        if (hadLink) _bridge?.Call("disconnect");
#endif
        SetState(BLEConnectionState.Disconnected);
        ClearSample();
        // The bridge closes its GATT in the disconnect callback; connecting before that would let
        // the callback close the NEW gatt. Wait for it (bounded).
        float t = 0f;
        while (_awaitingOldDisconnect && t < 2f) { t += Time.unscaledDeltaTime; yield return null; }
        _awaitingOldDisconnect = false;
        _switchCo = null;
        _switching = false;                // old link's queued packets are long gone
        ConnectForLimb(limb);              // re-arms auto-reconnect, picks saved address or scans for the user
    }

    private void ClearSample()
    {
        LatestSensorData = null;
        LastArrivalRealtime = float.NegativeInfinity;
        LastMeasurementRealtime = float.NegativeInfinity;
        BlePacketsReceived = 0;
        BleDataRateHz = 0f;
    }

    private static string Short(string address) =>
        string.IsNullOrEmpty(address) ? "none" : (address.Length > 8 ? address.Substring(address.Length - 8) : address);

    private void StartScanForUser()
    {
        StartScan();
        OnUserSelectionNeeded?.Invoke();
    }

    private void ConnectInternal(string address, Limb limb)
    {
        _pendingAddress = address;
        _pendingLimb = limb;
        SetState(BLEConnectionState.Connecting);
        CancelWatchdog();
        if (connectTimeout > 0f) _watchdogCo = StartCoroutine(ConnectWatchdog(connectTimeout));
#if UNITY_ANDROID && !UNITY_EDITOR
        _bridge?.Call("connectToDevice", address);
#endif
        Log($"limb={limb} connecting to {address}…");
    }

    /// <summary>Disconnect and cancel auto-reconnect.</summary>
    public void Disconnect()
    {
        if (_switchCo != null) { StopCoroutine(_switchCo); _switchCo = null; _awaitingOldDisconnect = false; }
        _switching = false;
        // The bridge answers with an async OnDisconnected; the flag keeps that from
        // scheduling a reconnect (and from silently reconnecting to the saved device).
        _userDisconnected = true;
        CancelReconnect();
        CancelWatchdog();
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
        // Plain text only: LiberationSans has no emoji glyphs, and every miss logs a TMP warning
        // with a stack trace on each LogText rebuild.
        Log($"BLE initialized: {(ok ? "OK" : "FAILED")}");
        if (ok && autoConnect && scanOnStart && !userSelectsDevice)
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

        if (autoConnect && !userSelectsDevice && ConnectionState == BLEConnectionState.Scanning)
            ConnectToDevice(address);
    }

    void OnScanStarted(string _) => SetState(BLEConnectionState.Scanning);

    void OnScanFailed(string code)
    {
        Log($"ERROR: Scan failed (error {code})");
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
        BLEConnectionState prev = ConnectionState;
        if (_awaitingOldDisconnect)
        {
            // The callback of the intentional limb-switch disconnect: nothing to recover.
            _awaitingOldDisconnect = false;
            Log("Old link closed (limb switch).");
            return;
        }
        CancelWatchdog();
        SetState(BLEConnectionState.Disconnected);
        LatestSensorData = null;
        BlePacketsReceived = 0;
        BleDataRateHz = 0f;
        Log("Disconnected.");

        if (_userDisconnected)
        {
            Log("User disconnect - no auto-reconnect; choose a device.");
            return;
        }
        if (!userSelectsDevice)
        {
            ScheduleReconnect();   // legacy scenes: rescan + connect to first found
            return;
        }

        bool wasLink = prev == BLEConnectionState.Ready || prev == BLEConnectionState.Connected ||
                       prev == BLEConnectionState.Discovering;
        bool wasAttempt = prev == BLEConnectionState.Connecting;
        if (!wasLink && !wasAttempt) return;   // e.g. a scan was running: nothing to recover

        if (wasLink) _reconnectAttempts = 0;   // fresh drop of a working link
        // Retry only after a drop of a working link, or while already inside a reconnect
        // sequence; a first connect attempt (Start BLE Tracking / user pick) that fails
        // goes straight to the picker.
        bool retry = wasLink || _reconnectAttempts > 0;
        if (retry && autoConnect && !string.IsNullOrEmpty(LastAddress) && _reconnectAttempts < maxAutoReconnects)
        {
            ScheduleReconnect();
            return;
        }
        // Saved device unreachable (or none): hand over to the user instead of looping.
        Log("Could not reach the saved device - scan and pick one.");
        StartScanForUser();
    }

    void OnReady(string _)
    {
        // Reset rate-tracking state for the new session
        BlePacketsReceived = 0;
        BleDataRateHz = 0f;
        _prevPacketCount = 0;
        _rateCalcTimer = 0f;

        CancelWatchdog();
        _reconnectAttempts = 0;
        _switching = false;
        // Saved for the limb this connection was made FOR, not whichever limb is active by now.
        if (!string.IsNullOrEmpty(_pendingAddress) && _pendingAddress != GetSavedAddress(_pendingLimb))
        {
            SetSavedAddress(_pendingLimb, _pendingAddress);
            Log($"limb={_pendingLimb} saved {_pendingAddress} as its device.");
        }

        SetState(BLEConnectionState.Ready);
        Log("Ready — receiving sensor data (1 kHz stream, ~60 Hz flush).");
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
        // A packet still queued from the link a limb switch just dropped must not reach the new limb.
        if (_switching) return;
        if (string.IsNullOrEmpty(payload)) return;

        // Batched format (BLEBridge 2026-12-11): "F~tNs;F~tNs;...|count|flushNs" — EVERY frame the
        // bridge decoded, oldest first. Older format "value|count" and bare "value" (editor) still work.
        int pipe1 = payload.IndexOf('|');
        string body = pipe1 >= 0 ? payload.Substring(0, pipe1) : payload;
        long flushNs = -1;
        if (pipe1 >= 0)
        {
            string rest = payload.Substring(pipe1 + 1);
            int pipe2 = rest.IndexOf('|');
            string countStr = pipe2 >= 0 ? rest.Substring(0, pipe2) : rest;
            if (int.TryParse(countStr, out int count)) BlePacketsReceived = count;
            if (pipe2 >= 0) long.TryParse(rest.Substring(pipe2 + 1), out flushNs);
        }

        float now = Time.realtimeSinceStartup;
        if (body.IndexOf('~') < 0)
        {
            ProcessFrame(body, now);   // legacy single value
            return;
        }

        // Java elapsedRealtime -> Unity realtime: the smallest (Unity receipt − Java flush) over recent
        // messages is the UnitySendMessage hop without its main-thread queueing delay.
        if (flushNs > 0) PushClockOffset(now - flushNs * 1e-9);

        int pos = 0;
        while (pos < body.Length)
        {
            int semi = body.IndexOf(';', pos);
            if (semi < 0) semi = body.Length;
            int tilde = body.IndexOf('~', pos);
            if (tilde > pos && tilde < semi)
            {
                string frame = body.Substring(pos, tilde - pos);
                float arrival = now;
                if (_clockOffsetCount > 0 &&
                    long.TryParse(body.Substring(tilde + 1, semi - tilde - 1), out long tNs))
                    arrival = Mathf.Min(now, (float)(tNs * 1e-9 + _clockOffsetMin));
                ProcessFrame(frame, arrival);
            }
            pos = semi + 1;
        }
    }

    // Sliding minimum of (Unity receipt time − Java flush time) over the last N batch messages.
    private const int ClockOffsetWindow = 240;   // ~4 s of 16 ms flushes
    private readonly double[] _clockOffsets = new double[ClockOffsetWindow];
    private int _clockOffsetHead, _clockOffsetCount;
    private double _clockOffsetMin;

    private void PushClockOffset(double offset)
    {
        _clockOffsets[_clockOffsetHead] = offset;
        _clockOffsetHead = (_clockOffsetHead + 1) % ClockOffsetWindow;
        if (_clockOffsetCount < ClockOffsetWindow) _clockOffsetCount++;
        double min = double.MaxValue;
        for (int i = 0; i < _clockOffsetCount; i++) if (_clockOffsets[i] < min) min = _clockOffsets[i];
        _clockOffsetMin = min;
    }


    /// <summary>One decoded frame: parse, time-stamp, log, raise events. Runs for EVERY frame the robot
    /// sent (~300 Hz), so several times per Unity frame; subscribers must be cheap.</summary>
    private void ProcessFrame(string sensorCsv, float arrival)
    {
        bool parsed = ArmSensorData.TryParse(sensorCsv, out ArmSensorData data);

        // Raw-payload diagnostics (see 2026-07-23 session). Throttled to ~1 Hz at 300 Hz after the
        // first 10 frames so the stream doesn't flood logcat.
        _dataLogCounter++;
        bool logThis = _dataLogCounter <= 10 || _dataLogCounter % 300 == 0;
        if (logThis)
        {
            if (parsed)
                Log($"RX #{_dataLogCounter} hex=\"{sensorCsv}\" (len={sensorCsv.Length}) → flex={data.flexAngle:F2}° force={data.force:F2} vel={data.velocity:F2} | pkts={BlePacketsReceived}");
            else
                Log($"RX #{_dataLogCounter} hex=\"{sensorCsv}\" (len={sensorCsv.Length}) → UNPARSEABLE | pkts={BlePacketsReceived}");
        }

        if (parsed)
        {
            LastArrivalRealtime = arrival;
            LastMeasurementRealtime = Timing.OnPacket(arrival, data);
            if (arrival - _lastTimingLog > 10f)
            {
                _lastTimingLog = arrival;
                Log($"[BLE timing] {Timing.Summary()}");
            }
            LatestSensorData = data;
            if (Tracking.HeadsetSessionLog.IsRecording)
                Tracking.HeadsetSessionLog.RecordBle(data, arrival, LastMeasurementRealtime,
                    BlePacketsReceived, ConnectionState);
            // Raised for every parsed packet, even with BLE tracking off (DataStreamEnabled=false), so the
            // vision-referenced sweep calibration can read the sensor while vision stays the only driver.
            OnRawSensorDataReceived?.Invoke(data);
            if (DataStreamEnabled)
                OnSensorDataReceived?.Invoke(data);
        }
        else if (!logThis)
        {
            // Ensure unparseable frames are always visible even when the throttle above would skip them.
            Log($"Unparseable: \"{sensorCsv}\" (len={sensorCsv.Length})");
        }
    }

    private int _dataLogCounter;

    void OnError(string msg) => Log($"ERROR: {msg}");

    // ReSharper restore UnusedMember.Local

    // ── Internal helpers ────────────────────────────────────────

    private void SetState(BLEConnectionState next)
    {
        if (ConnectionState == next) return;
        ConnectionState = next;
        if (Tracking.HeadsetSessionLog.IsRecording)
            Tracking.HeadsetSessionLog.RecordEvent("ble_state", next.ToString());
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
        _reconnectCo = null;
        string last = GetSavedAddress(ConnectLimb);
        if (userSelectsDevice && !string.IsNullOrEmpty(last))
        {
            _reconnectAttempts++;
            Log($"Auto-reconnect attempt {_reconnectAttempts}/{maxAutoReconnects} to {last} (limb={ConnectLimb}).");
            ConnectInternal(last, ConnectLimb);
        }
        else
            StartScan();
    }

    private void CancelWatchdog()
    {
        if (_watchdogCo != null)
        {
            StopCoroutine(_watchdogCo);
            _watchdogCo = null;
        }
    }

    /// <summary>A connect that never reaches Ready (device off / out of range) otherwise just hangs.</summary>
    private IEnumerator ConnectWatchdog(float seconds)
    {
        yield return new WaitForSeconds(seconds);
        _watchdogCo = null;
        if (ConnectionState == BLEConnectionState.Ready || ConnectionState == BLEConnectionState.Disconnected ||
            ConnectionState == BLEConnectionState.Scanning)
            yield break;

        Log($"Connection timed out after {seconds:F0}s.");
        // Tell the bridge to drop the half-open GATT. Its async OnDisconnected then arrives
        // with state already Disconnected and is ignored (nothing left to recover).
#if UNITY_ANDROID && !UNITY_EDITOR
        _bridge?.Call("disconnect");
#endif
        SetState(BLEConnectionState.Disconnected);
        if (userSelectsDevice)
        {
            if (autoConnect && !_userDisconnected && _reconnectAttempts > 0 &&
                _reconnectAttempts < maxAutoReconnects)
                ScheduleReconnect();
            else
                StartScanForUser();
        }
        else
            ScheduleReconnect();
    }
}
