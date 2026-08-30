// ──────────────────────────────────────────────────────────────
// BLEConnectionUI.cs
// Unity UI companion for HM10BluetoothManager.
//
// Port of BluetoothScannerView.swift — provides:
//   • Status banner with state indicator + live sensor readout
//   • Scan / Disconnect button
//   • Discovered device list (with per-device Connect buttons)
//   • Scrollable debug log terminal (mirrors BLELogEntry)
//   • Send bar for manual data transmission
//
// This script does NOT create UI elements. You build the Canvas
// in the editor, then drag references into the Inspector slots.
// See the UI SETUP GUIDE at the bottom of this file.
// ──────────────────────────────────────────────────────────────

using System;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.UI;
using TMPro;

/// <summary>
/// Wires a Unity Canvas UI to <see cref="HM10BluetoothManager"/>.
/// Mirrors the layout / behaviour of the AVP
/// <c>BluetoothScannerView</c>.
/// </summary>
public class BLEConnectionUI : MonoBehaviour
{
    // ═══════════════════════════════════════════════════════════
    //  INSPECTOR REFERENCES
    // ═══════════════════════════════════════════════════════════

    [Header("BLE Manager")]
    [Tooltip("Auto-finds HM10BluetoothManager.Instance if left empty.")]
    public HM10BluetoothManager bleManager;

    // ── Status Banner ───────────────────────────────────────────

    [Header("Status Banner")]
    [Tooltip("Small Image used as the coloured status dot.")]
    public Image statusDot;

    [Tooltip("Displays the connection state text (e.g. 'Ready').")]
    public TMP_Text statusLabel;

    [Tooltip("Shows live sensor values when connected (e.g. 'flex: 45.0°').")]
    public TMP_Text sensorReadoutLabel;

    [Tooltip("Shows BLE data rate stats (e.g. 'BLE: 1002 Hz | 54321 pkts').\nLeave empty to skip.")]
    public TMP_Text dataRateLabel;

    // ── Action Buttons ──────────────────────────────────────────

    [Header("Action Buttons")]
    [Tooltip("Scan / Disconnect toggle button.")]
    public Button actionButton;

    [Tooltip("Label on the action button.")]
    public TMP_Text actionButtonLabel;

    // ── Device List ─────────────────────────────────────────────

    [Header("Device List")]
    [Tooltip("Parent container for discovered device rows.\n" +
             "Must have a Vertical Layout Group.")]
    public Transform deviceListContainer;

    [Tooltip("Prefab for a single device row.\n" +
             "Must contain: TMP_Text 'DeviceName', TMP_Text 'DeviceAddress', Button 'ConnectButton'.")]
    public GameObject deviceRowPrefab;

    // ── Debug Log Terminal ───────────────────────────────────────

    [Header("Debug Log")]
    [Tooltip("TMP_Text component that shows the scrolling log.\n" +
             "Place inside a ScrollRect for auto-scroll behaviour.")]
    public TMP_Text logText;

    [Tooltip("Optional ScrollRect wrapping the logText.\n" +
             "If assigned, auto-scrolls to bottom on new entries.")]
    public ScrollRect logScrollRect;

    [Tooltip("Maximum number of log lines to keep.")]
    public int maxLogLines = 200;

    // ── Send Bar ────────────────────────────────────────────────

    [Header("Send Bar (optional)")]
    [Tooltip("Input field for manual message sending.")]
    public TMP_InputField sendInputField;

    [Tooltip("Send button.")]
    public Button sendButton;

    // ═══════════════════════════════════════════════════════════
    //  STATE
    // ═══════════════════════════════════════════════════════════

    private readonly List<string> _logLines = new List<string>();
    private readonly List<GameObject> _deviceRows = new List<GameObject>();
    private bool _logScrollPending;

    // ── Colours matching the Swift statusColor computed property ─
    private static readonly Color ColorDisconnected = Color.gray;
    private static readonly Color ColorScanning     = new Color(1f, 0.65f, 0f); // orange
    private static readonly Color ColorConnecting   = new Color(1f, 0.65f, 0f); // orange
    private static readonly Color ColorConnected    = Color.yellow;
    private static readonly Color ColorDiscovering   = Color.cyan;
    private static readonly Color ColorReady        = Color.green;

    // ═══════════════════════════════════════════════════════════
    //  LIFECYCLE
    // ═══════════════════════════════════════════════════════════

    void OnEnable()
    {
        ConfigureLogViewport();

        if (bleManager == null)
            bleManager = HM10BluetoothManager.Instance;

        if (bleManager == null)
        {
            Debug.LogError("[BLE UI] No HM10BluetoothManager found!");
            return;
        }

        bleManager.OnStateChanged      += HandleStateChanged;
        bleManager.OnLog                += HandleLog;
        bleManager.OnSensorDataReceived += HandleSensorData;

        // Wire buttons
        if (actionButton != null)
            actionButton.onClick.AddListener(OnActionButtonClicked);

        if (sendButton != null)
            sendButton.onClick.AddListener(OnSendClicked);

        if (sendInputField != null)
            sendInputField.onSubmit.AddListener(_ => OnSendClicked());

        // Sync to current state
        RefreshStatusBanner(bleManager.ConnectionState);
        RefreshActionButton(bleManager.ConnectionState);
        RefreshDeviceList();
        RefreshSensorReadout(bleManager.LatestSensorData);
        RefreshDataRate();
    }

    void OnDisable()
    {
        if (bleManager != null)
        {
            bleManager.OnStateChanged      -= HandleStateChanged;
            bleManager.OnLog                -= HandleLog;
            bleManager.OnSensorDataReceived -= HandleSensorData;
        }

        if (actionButton != null)
            actionButton.onClick.RemoveListener(OnActionButtonClicked);

        if (sendButton != null)
            sendButton.onClick.RemoveListener(OnSendClicked);
    }

    void Update()
    {
        // Refresh the data-rate label every frame (it reads from the
        // manager's computed BleDataRateHz which updates every 1 s).
        if (bleManager != null &&
            bleManager.ConnectionState == BLEConnectionState.Ready)
        {
            RefreshDataRate();
        }
    }

    void LateUpdate()
    {
        if (!_logScrollPending) return;
        ScrollLogToBottom();
    }

    // ═══════════════════════════════════════════════════════════
    //  EVENT HANDLERS
    // ═══════════════════════════════════════════════════════════

    private void HandleStateChanged(BLEConnectionState state)
    {
        RefreshStatusBanner(state);
        RefreshActionButton(state);
        RefreshDeviceList();
        RefreshSendBar(state);
    }

    private void HandleLog(string message)
    {
        string timestamp = DateTime.Now.ToString("HH:mm:ss");
        string line = $"<color=#888>[{timestamp}]</color> {message}";

        _logLines.Add(line);

        // Trim oldest lines like the Swift code (max 200)
        while (_logLines.Count > maxLogLines)
            _logLines.RemoveAt(0);

        if (logText != null)
        {
            logText.text = string.Join("\n", _logLines);
            _logScrollPending = true;
        }
    }

    private void HandleSensorData(ArmSensorData data)
    {
        RefreshSensorReadout(data);
    }

    // ═══════════════════════════════════════════════════════════
    //  UI REFRESH
    // ═══════════════════════════════════════════════════════════

    // ── Status Banner ───────────────────────────────────────────

    private void RefreshStatusBanner(BLEConnectionState state)
    {
        // Status dot colour
        if (statusDot != null)
            statusDot.color = GetStatusColor(state);

        // Status text
        if (statusLabel != null)
            statusLabel.text = GetStatusText(state);
    }

    private void RefreshSensorReadout(ArmSensorData? data)
    {
        if (sensorReadoutLabel == null) return;

        if (data.HasValue)
        {
            sensorReadoutLabel.gameObject.SetActive(true);
            sensorReadoutLabel.text = data.Value.LogDescription;
        }
        else
        {
            sensorReadoutLabel.gameObject.SetActive(false);
        }
    }

    private void RefreshDataRate()
    {
        if (dataRateLabel == null) return;

        if (bleManager != null &&
            bleManager.ConnectionState == BLEConnectionState.Ready)
        {
            dataRateLabel.gameObject.SetActive(true);
            float hz = bleManager.BleDataRateHz;
            int pkts = bleManager.BlePacketsReceived;
            dataRateLabel.text = $"BLE: {hz:F0} Hz | {pkts:N0} pkts";
        }
        else
        {
            dataRateLabel.gameObject.SetActive(false);
        }
    }

    // ── Action Button ───────────────────────────────────────────

    private void RefreshActionButton(BLEConnectionState state)
    {
        if (actionButton == null || actionButtonLabel == null) return;

        switch (state)
        {
            case BLEConnectionState.Disconnected:
                actionButtonLabel.text = "Scan";
                actionButton.interactable = true;
                break;

            case BLEConnectionState.Scanning:
                actionButtonLabel.text = "Stop Scan";
                actionButton.interactable = true;
                break;

            case BLEConnectionState.Connecting:
            case BLEConnectionState.Connected:
            case BLEConnectionState.Discovering:
                actionButtonLabel.text = "Disconnect";
                actionButton.interactable = true;
                break;

            case BLEConnectionState.Ready:
                actionButtonLabel.text = "Disconnect";
                actionButton.interactable = true;
                break;
        }
    }

    private void OnActionButtonClicked()
    {
        if (bleManager == null) return;

        switch (bleManager.ConnectionState)
        {
            case BLEConnectionState.Disconnected:
                bleManager.StartScan();
                break;

            case BLEConnectionState.Scanning:
                bleManager.StopScan();
                break;

            default: // Connecting / Connected / Discovering / Ready
                bleManager.Disconnect();
                break;
        }
    }

    // ── Device List ─────────────────────────────────────────────

    private void RefreshDeviceList()
    {
        if (deviceListContainer == null || deviceRowPrefab == null) return;

        // Clear existing rows
        foreach (var row in _deviceRows)
        {
            if (row != null) Destroy(row);
        }
        _deviceRows.Clear();

        // Only show the list when disconnected / scanning
        bool showList = bleManager.ConnectionState == BLEConnectionState.Disconnected ||
                        bleManager.ConnectionState == BLEConnectionState.Scanning;

        deviceListContainer.gameObject.SetActive(showList);

        if (!showList) return;

        // Create a row for each discovered device
        foreach (var (devName, address) in bleManager.DiscoveredDevices)
        {
            GameObject row = Instantiate(deviceRowPrefab, deviceListContainer);
            row.SetActive(true);
            _deviceRows.Add(row);

            // Find child components by name
            TMP_Text nameText = FindChildText(row.transform, "DeviceName");
            TMP_Text addrText = FindChildText(row.transform, "DeviceAddress");
            Button   connectBtn = FindChildButton(row.transform, "ConnectButton");

            if (nameText != null)
            {
                if (string.IsNullOrEmpty(devName) || devName == "Unknown Device")
                {
                    // If name is missing, show address suffix so multiple 'Unknown' devices are distinct
                    string shortAddr = address.Length > 5 ? address.Substring(address.Length - 5) : address;
                    nameText.text = $"Unknown [{shortAddr}]";
                }
                else
                {
                    nameText.text = devName;
                }
            }

            if (addrText != null)
                addrText.text = address;

            if (connectBtn != null)
            {
                string capturedAddress = address; // closure capture
                connectBtn.onClick.AddListener(() =>
                {
                    bleManager.ConnectToDevice(capturedAddress);
                });
            }
        }
    }

    // ── Send Bar ────────────────────────────────────────────────

    private void RefreshSendBar(BLEConnectionState state)
    {
        bool ready = (state == BLEConnectionState.Ready);

        if (sendButton != null)
            sendButton.interactable = ready;

        if (sendInputField != null)
            sendInputField.interactable = ready;
    }

    private void OnSendClicked()
    {
        if (bleManager == null || sendInputField == null) return;

        string msg = sendInputField.text.Trim();
        if (string.IsNullOrEmpty(msg)) return;

        bleManager.SendData(msg);
        HandleLog($"<color=#5599FF>→ {msg}</color>");
        sendInputField.text = "";
        sendInputField.ActivateInputField(); // keep focus
    }

    // ═══════════════════════════════════════════════════════════
    //  HELPERS
    // ═══════════════════════════════════════════════════════════

    private void ConfigureLogViewport()
    {
        if (logScrollRect == null || logText == null) return;

        // The shipped scene contains the expected Viewport/Content hierarchy, but the
        // ScrollRect's serialized references are empty. Recover them from the assigned
        // LogText so the monitor remains functional without rewriting the scene asset.
        RectTransform content = logScrollRect.content != null
            ? logScrollRect.content
            : logText.rectTransform.parent as RectTransform;
        RectTransform viewport = logScrollRect.viewport != null
            ? logScrollRect.viewport
            : content != null ? content.parent as RectTransform : null;

        if (content == null || viewport == null) return;

        logScrollRect.content = content;
        logScrollRect.viewport = viewport;
        logScrollRect.horizontal = false;
        logScrollRect.vertical = true;

        ContentSizeFitter fitter = content.GetComponent<ContentSizeFitter>();
        if (fitter == null) fitter = content.gameObject.AddComponent<ContentSizeFitter>();
        fitter.enabled = true;
        fitter.horizontalFit = ContentSizeFitter.FitMode.Unconstrained;
        fitter.verticalFit = ContentSizeFitter.FitMode.PreferredSize;

        content.anchorMin = new Vector2(0f, 1f);
        content.anchorMax = new Vector2(1f, 1f);
        content.pivot = new Vector2(0.5f, 1f);
        _logScrollPending = true;
    }

    private void ScrollLogToBottom()
    {
        _logScrollPending = false;
        if (logScrollRect == null || logScrollRect.content == null) return;

        // TextMeshPro and the layout group update after the log event. Rebuild once in
        // LateUpdate, then move to the newest line using the final content bounds.
        if (logText != null) logText.ForceMeshUpdate();
        LayoutRebuilder.ForceRebuildLayoutImmediate(logScrollRect.content);
        Canvas.ForceUpdateCanvases();
        logScrollRect.StopMovement();
        logScrollRect.verticalNormalizedPosition = 0f;
    }

    private static Color GetStatusColor(BLEConnectionState state)
    {
        return state switch
        {
            BLEConnectionState.Disconnected => ColorDisconnected,
            BLEConnectionState.Scanning     => ColorScanning,
            BLEConnectionState.Connecting   => ColorConnecting,
            BLEConnectionState.Connected    => ColorConnected,
            BLEConnectionState.Discovering  => ColorDiscovering,
            BLEConnectionState.Ready        => ColorReady,
            _ => ColorDisconnected,
        };
    }

    private static string GetStatusText(BLEConnectionState state)
    {
        return state switch
        {
            BLEConnectionState.Disconnected => "Disconnected",
            BLEConnectionState.Scanning     => "Scanning…",
            BLEConnectionState.Connecting   => "Connecting…",
            BLEConnectionState.Connected    => "Connected",
            BLEConnectionState.Discovering  => "Discovering Services…",
            BLEConnectionState.Ready        => "Ready",
            _ => "Unknown",
        };
    }

    private static TMP_Text FindChildText(Transform parent, string childName)
    {
        Transform child = parent.Find(childName);
        return child != null ? child.GetComponent<TMP_Text>() : null;
    }

    private static Button FindChildButton(Transform parent, string childName)
    {
        Transform child = parent.Find(childName);
        return child != null ? child.GetComponent<Button>() : null;
    }
}

// ══════════════════════════════════════════════════════════════
//  UI SETUP GUIDE
// ══════════════════════════════════════════════════════════════
//
//  This mirrors the SwiftUI BluetoothScannerView layout.
//  Build the following hierarchy on a World-Space Canvas
//  (or Screen-Space Overlay if you prefer a HUD).
//
//  ┌─────────────────────────────────────────────────────────┐
//  │  BLECanvas  (Canvas, World Space)                       │
//  │  └── BLEConnectionUI.cs                                 │
//  │  └── TrackedDeviceGraphicRaycaster                      │
//  │                                                         │
//  │  ┌─── StatusBanner (HorizontalLayoutGroup, Panel) ────┐ │
//  │  │  ● StatusDot     (Image, 16x16, circular)          │ │
//  │  │  StatusLabel     (TMP_Text: "Disconnected")        │ │
//  │  │  <Spacer>        (LayoutElement, flexibleWidth=1)  │ │
//  │  │  SensorReadout   (TMP_Text, green, monospace)      │ │
//  │  └────────────────────────────────────────────────────-┘ │
//  │                                                         │
//  │  ┌─── DeviceListContainer (VerticalLayoutGroup) ──────┐ │
//  │  │  (populated at runtime from deviceRowPrefab)       │ │
//  │  └────────────────────────────────────────────────────-┘ │
//  │                                                         │
//  │  ┌─── LogArea (ScrollRect) ───────────────────────────┐ │
//  │  │  ┌── Viewport (Mask) ──────────────────────────┐   │ │
//  │  │  │  └── Content (ContentSizeFitter: Vert Pref) │   │ │
//  │  │  │       └── LogText  (TMP_Text, monospace)    │   │ │
//  │  │  └─────────────────────────────────────────────┘   │ │
//  │  └────────────────────────────────────────────────────-┘ │
//  │                                                         │
//  │  ┌─── BottomBar (HorizontalLayoutGroup) ──────────────┐ │
//  │  │  SendInputField (TMP_InputField, flex=1)           │ │
//  │  │  ActionButton   (Button + TMP_Text "Scan")         │ │
//  │  │  SendButton     (Button, label "Send")             │ │
//  │  └────────────────────────────────────────────────────-┘ │
//  └─────────────────────────────────────────────────────────┘
//
//  ── DeviceRowPrefab ─────────────────────────────────────────
//  Save as a Prefab in your project:
//
//    DeviceRow  (HorizontalLayoutGroup, height ~60)
//    ├── DeviceName     (TMP_Text, "Unknown Device", bold)
//    ├── DeviceAddress  (TMP_Text, caption style, grey)
//    └── ConnectButton  (Button + TMP_Text "Connect")
//
//  ── Wiring in Inspector ─────────────────────────────────────
//
//  1. Select BLECanvas → BLEConnectionUI component
//  2. Drag references:
//
//     Field                →  Element
//     ─────────────────────────────────────────
//     Ble Manager          →  (leave empty — auto-finds singleton)
//     Status Dot           →  StatusDot Image
//     Status Label         →  StatusLabel TMP_Text
//     Sensor Readout Label →  SensorReadout TMP_Text
//     Action Button        →  ActionButton Button
//     Action Button Label  →  ActionButton's child TMP_Text
//     Device List Container→  DeviceListContainer Transform
//     Device Row Prefab    →  DeviceRow.prefab (from Project)
//     Log Text             →  LogText TMP_Text
//     Log Scroll Rect      →  LogArea ScrollRect
//     Send Input Field     →  SendInputField TMP_InputField
//     Send Button          →  SendButton Button
//
//  ── Key Settings ────────────────────────────────────────────
//
//  • LogText:          Overflow = Overflow, alignment = top-left,
//                      richText = ON, enableWordWrapping = ON
//  • Content (parent): ContentSizeFitter → Vertical = Preferred Size
//  • StatusDot:        Set sprite to a circle (UI/Circle or Knob)
//                      Preserve Aspect = true
//  • SensorReadout:    Font style = monospace, colour = green
//  • Canvas:           For World Space → scale 0.001,0.001,0.001
//                      For VR interaction → add
//                      TrackedDeviceGraphicRaycaster (NOT GraphicRaycaster)
//
