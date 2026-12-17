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
using System.Linq;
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
             "Must contain (at any depth): TMP_Text 'DeviceName', TMP_Text 'DeviceAddress', Button 'ConnectButton'.")]
    public GameObject deviceRowPrefab;

    // Renamed from maxVisibleDeviceRows (scenes stored 4): the stored value is dropped so the
    // default below applies without editing the scenes.
    [Tooltip("Rows shown before the device list starts scrolling (8 devices fit at once). " +
             "The list shrinks to fit fewer devices.")]
    public int maxDeviceRows = 8;

    [Tooltip("Height of one device row. Smaller than the prefab's 60 so 8 rows fit the 800 px canvas.")]
    public float deviceRowHeight = 46f;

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

    [Tooltip("Maximum characters kept in the log. One TMP mesh tops out near 16k glyphs " +
             "(65k vertices), and the whole text is re-laid-out on every new line.")]
    public int maxLogCharacters = 12000;

    [Tooltip("Log font size. The scene's 24 pt fit ~45 characters per line.")]
    public float logFontSize = 18f;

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
    private int _logCharacterCount;

    private bool _layoutConfigured;
    private GameObject _deviceListRoot;
    private LayoutElement _deviceListLayout;
    private TMP_Text _deviceListEmptyLabel;
    private int _renderedDeviceCount = -1;
    private GameObject _detailBanner;

    // Runtime-built "Assign to: [Arm] [Leg]" selector + saved-address row (above the device list).
    private GameObject _assignRoot;
    private Limb _assignLimb = Limb.Arm;
    private Image _armSelectImage, _legSelectImage;
    private TMP_Text _armSavedText, _legSavedText;
    private Button _armForgetButton, _legForgetButton;
    private Color _buttonColor = new Color(0.85f, 0.85f, 0.85f, 1f);
    private static readonly Color AssignSelectedColor = new Color(0.35f, 0.75f, 0.45f, 1f);

    private const float DeviceListSpacing = 4f;
    private const int DeviceListPadding = 6;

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
        ConfigureLayout();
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
        bleManager.OnSavedAddressChanged += HandleSavedAddressChanged;
        LimbRigManager.LimbChanged += HandleLimbChanged;

        // The selector starts on the limb the latest connect attempt is for (the active limb,
        // or the one being switched to) so a picker raised by a limb switch is preset correctly.
        _assignLimb = bleManager.ConnectLimb;
        RefreshAssignRow();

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
        RefreshSendBar(bleManager.ConnectionState);
    }

    void OnDisable()
    {
        if (bleManager != null)
        {
            bleManager.OnStateChanged      -= HandleStateChanged;
            bleManager.OnLog                -= HandleLog;
            bleManager.OnSensorDataReceived -= HandleSensorData;
            bleManager.OnSavedAddressChanged -= HandleSavedAddressChanged;
        }
        LimbRigManager.LimbChanged -= HandleLimbChanged;

        if (actionButton != null)
            actionButton.onClick.RemoveListener(OnActionButtonClicked);

        if (sendButton != null)
            sendButton.onClick.RemoveListener(OnSendClicked);
    }

    void Update()
    {
        if (bleManager == null) return;

        // Refresh the data-rate label every frame (it reads from the
        // manager's computed BleDataRateHz which updates every 1 s).
        if (bleManager.ConnectionState == BLEConnectionState.Ready)
            RefreshDataRate();

        // The manager raises no event when a device is found, only on state changes,
        // so devices discovered mid-scan never reached the list until the scan ended.
        if (bleManager.ConnectionState == BLEConnectionState.Scanning &&
            bleManager.DiscoveredDevices.Count != _renderedDeviceCount)
        {
            RefreshDeviceList();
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
        _logCharacterCount += line.Length + 1;

        // Trim oldest lines like the Swift code (max 200), and by size so a burst of
        // long lines cannot push the text past TMP's single-mesh limit.
        while (_logLines.Count > 1 &&
               (_logLines.Count > maxLogLines || _logCharacterCount > maxLogCharacters))
        {
            _logCharacterCount -= _logLines[0].Length + 1;
            _logLines.RemoveAt(0);
        }

        if (logText != null)
        {
            logText.text = string.Join("\n", _logLines);
            // Follow new lines only while the reader is at the bottom: scrolling up to
            // read an earlier error should not be yanked back down by the next packet.
            if (logScrollRect == null || logScrollRect.verticalNormalizedPosition <= 0.02f)
                _logScrollPending = true;
        }
    }

    private void HandleSavedAddressChanged(Limb _)
    {
        RefreshAssignRow();
        RefreshDeviceList();
    }

    private void HandleLimbChanged(Limb limb)
    {
        _assignLimb = limb;
        RefreshAssignRow();
        RefreshDeviceList();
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

        // Live readout + data rate only mean something once the link is up.
        if (_detailBanner != null)
            _detailBanner.SetActive(state == BLEConnectionState.Ready);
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
        if (deviceListContainer == null || deviceRowPrefab == null || bleManager == null) return;

        // Clear existing rows. Deactivate first: Destroy is deferred to end of frame and
        // a still-active row would be counted by the layout once more.
        foreach (var row in _deviceRows)
        {
            if (row == null) continue;
            row.SetActive(false);
            Destroy(row);
        }
        _deviceRows.Clear();

        // Only show the list when disconnected / scanning
        BLEConnectionState state = bleManager.ConnectionState;
        bool showList = state == BLEConnectionState.Disconnected ||
                        state == BLEConnectionState.Scanning;

        GameObject listRoot = _deviceListRoot != null ? _deviceListRoot : deviceListContainer.gameObject;
        listRoot.SetActive(showList);
        if (_assignRoot != null) _assignRoot.SetActive(showList);
        _renderedDeviceCount = bleManager.DiscoveredDevices.Count;

        if (!showList) return;

        // Named devices first: a scan in a lab returns dozens of anonymous advertisers,
        // and the arm sensor advertises a name (stable sort keeps discovery order otherwise).
        var devices = bleManager.DiscoveredDevices.OrderBy(d => IsUnnamed(d.name) ? 1 : 0).ToList();

        if (_deviceListEmptyLabel != null)
        {
            _deviceListEmptyLabel.gameObject.SetActive(devices.Count == 0);
            _deviceListEmptyLabel.text = state == BLEConnectionState.Scanning
                ? "Scanning… devices appear here as they are found."
                : "No devices. Press Scan to search for the arm sensor.";
        }
        ResizeDeviceList(devices.Count);

        // Create a row for each discovered device
        foreach (var (devName, address) in devices)
        {
            GameObject row = Instantiate(deviceRowPrefab, deviceListContainer);
            row.SetActive(true);
            _deviceRows.Add(row);
            LayoutElement rowLayout = AdaptiveUi.GetOrAdd<LayoutElement>(row);
            rowLayout.minHeight = rowLayout.preferredHeight = DeviceRowHeight();
            rowLayout.flexibleHeight = 0f;
            AdaptiveUi.FitButtonLabels(row.transform, 22f);

            // Find child components by name
            TMP_Text nameText = FindChildText(row.transform, "DeviceName");
            TMP_Text addrText = FindChildText(row.transform, "DeviceAddress");
            Button   connectBtn = FindChildButton(row.transform, "ConnectButton");

            // The rows are shorter at runtime (DeviceRowHeight) than the prefab's 60 px, so the
            // fixed 22/14 pt texts no longer fit their ~21/13 px slots and the prefab's Ellipsis
            // overflow then drops the whole line: name and address rendered EMPTY on the headset
            // (TMP characterCount 0) while the auto-sized Connect label still showed.
            FitRowText(nameText, 11f, 22f);
            FitRowText(addrText, 9f, 16f);

            if (nameText != null)
            {
                if (IsUnnamed(devName))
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
            {
                string tag = "";
                if (address == bleManager.GetSavedAddress(Limb.Arm)) tag += "  [ARM]";
                if (address == bleManager.GetSavedAddress(Limb.Leg)) tag += "  [LEG]";
                addrText.text = address + tag;
            }

            if (connectBtn != null)
            {
                string capturedAddress = address; // closure capture
                connectBtn.onClick.AddListener(() => OnDevicePicked(capturedAddress));
            }
        }
    }

    // ── Limb assignment ─────────────────────────────────────────

    /// <summary>
    /// Picking a row assigns that module to the limb selected in "Assign to". For the ACTIVE limb it
    /// connects (and the address is saved on Ready). For the other limb it only saves the address:
    /// connecting would feed that module's angle into the rig that is currently being tracked.
    /// </summary>
    private void OnDevicePicked(string address)
    {
        if (bleManager == null) return;
        Limb limb = _assignLimb;
        string unused = bleManager.GetSavedAddress(limb == Limb.Arm ? Limb.Leg : Limb.Arm);
        if (unused == address)
            Debug.LogWarning($"[BLE UI] {address} is also assigned to the other limb; one HM-10 module can only be on one robot.");
        if (limb == LimbRigManager.CurrentLimb)
        {
            Debug.Log($"[BLE] limb={limb} connect {address} (picked)");
            bleManager.ConnectToDevice(address, limb);
        }
        else
        {
            Debug.Log($"[BLE] limb={limb} assigned {address} (not the active limb: saved, not connected)");
            bleManager.SetSavedAddress(limb, address);
        }
    }

    private void SetAssignLimb(Limb limb)
    {
        _assignLimb = limb;
        RefreshAssignRow();
    }

    private static string ShortAddress(string address) =>
        string.IsNullOrEmpty(address) ? "none" : (address.Length > 8 ? address.Substring(address.Length - 8) : address);

    private void RefreshAssignRow()
    {
        if (_assignRoot == null || bleManager == null) return;
        if (_armSelectImage != null)
            _armSelectImage.color = _assignLimb == Limb.Arm ? AssignSelectedColor : _buttonColor;
        if (_legSelectImage != null)
            _legSelectImage.color = _assignLimb == Limb.Leg ? AssignSelectedColor : _buttonColor;
        string arm = bleManager.GetSavedAddress(Limb.Arm), leg = bleManager.GetSavedAddress(Limb.Leg);
        if (_armSavedText != null) _armSavedText.text = $"Arm: {ShortAddress(arm)}";
        if (_legSavedText != null) _legSavedText.text = $"Leg: {ShortAddress(leg)}";
        if (_armForgetButton != null) _armForgetButton.interactable = !string.IsNullOrEmpty(arm);
        if (_legForgetButton != null) _legForgetButton.interactable = !string.IsNullOrEmpty(leg);
    }

    /// <summary>Builds the selector (above the device list) in code: the canvas is scene-authored.</summary>
    private void BuildAssignRow()
    {
        if (_assignRoot != null || _deviceListRoot == null) return;
        Transform parent = _deviceListRoot.transform.parent;
        if (parent == null) return;

        TMP_FontAsset font = statusLabel != null ? statusLabel.font : null;
        Image styleSource = actionButton != null ? actionButton.GetComponent<Image>() : null;
        if (styleSource != null) _buttonColor = styleSource.color;

        _assignRoot = new GameObject("AssignToRows", typeof(RectTransform), typeof(VerticalLayoutGroup),
            typeof(LayoutElement));
        _assignRoot.transform.SetParent(parent, false);
        _assignRoot.transform.SetSiblingIndex(_deviceListRoot.transform.GetSiblingIndex());
        var v = _assignRoot.GetComponent<VerticalLayoutGroup>();
        v.childControlWidth = v.childControlHeight = true;
        v.childForceExpandWidth = true; v.childForceExpandHeight = false;
        v.spacing = 4f;
        var rootLayout = _assignRoot.GetComponent<LayoutElement>();
        rootLayout.minHeight = rootLayout.preferredHeight = 2 * AssignRowHeight + 4f;
        rootLayout.flexibleHeight = 0f;

        // Row 1: Assign to: [Arm] [Leg]
        Transform r1 = MakeRow("AssignTo", font);
        MakeLabel(r1, "Assign to:", font, 100f, 0f);
        _armSelectImage = MakeButton(r1, "AssignArm", "Arm", font, styleSource, 0f, 1f,
            () => SetAssignLimb(Limb.Arm), out _);
        _legSelectImage = MakeButton(r1, "AssignLeg", "Leg", font, styleSource, 0f, 1f,
            () => SetAssignLimb(Limb.Leg), out _);

        // Row 2: saved addresses + Forget per limb
        Transform r2 = MakeRow("Saved", font);
        _armSavedText = MakeLabel(r2, "Arm: none", font, 0f, 1f);
        MakeButton(r2, "ForgetArm", "Forget", font, styleSource, 84f, 0f, () => ForgetLimb(Limb.Arm), out _armForgetButton);
        _legSavedText = MakeLabel(r2, "Leg: none", font, 0f, 1f);
        MakeButton(r2, "ForgetLeg", "Forget", font, styleSource, 84f, 0f, () => ForgetLimb(Limb.Leg), out _legForgetButton);

        _assignRoot.SetActive(_deviceListRoot.activeSelf);
        RefreshAssignRow();
    }

    private const float AssignRowHeight = 38f;

    private void ForgetLimb(Limb limb)
    {
        if (bleManager == null) return;
        Debug.Log($"[BLE] limb={limb} forget {bleManager.GetSavedAddress(limb)}");
        bleManager.ClearSavedAddress(limb);
    }

    private Transform MakeRow(string name, TMP_FontAsset font)
    {
        var go = new GameObject(name, typeof(RectTransform), typeof(HorizontalLayoutGroup), typeof(LayoutElement));
        go.transform.SetParent(_assignRoot.transform, false);
        var h = go.GetComponent<HorizontalLayoutGroup>();
        h.childControlWidth = h.childControlHeight = true;
        h.childForceExpandWidth = false; h.childForceExpandHeight = true;
        h.spacing = 6f;
        h.childAlignment = TextAnchor.MiddleLeft;
        var le = go.GetComponent<LayoutElement>();
        le.minHeight = le.preferredHeight = AssignRowHeight;
        le.flexibleHeight = 0f;
        return go.transform;
    }

    private static TMP_Text MakeLabel(Transform row, string text, TMP_FontAsset font, float width, float flex)
    {
        var go = new GameObject("Label", typeof(RectTransform), typeof(TextMeshProUGUI), typeof(LayoutElement));
        go.transform.SetParent(row, false);
        var t = go.GetComponent<TextMeshProUGUI>();
        if (font != null) t.font = font;
        t.text = text;
        t.color = Color.white;
        t.alignment = TextAlignmentOptions.MidlineLeft;
        t.raycastTarget = false;
        AdaptiveUi.SetAutoSize(t, 12f, 22f, wrap: false);
        var le = go.GetComponent<LayoutElement>();
        le.preferredWidth = width; le.minWidth = 0f; le.flexibleWidth = flex;
        return t;
    }

    private static Image MakeButton(Transform row, string name, string label, TMP_FontAsset font, Image style,
        float width, float flex, UnityEngine.Events.UnityAction onClick, out Button button)
    {
        var go = new GameObject(name, typeof(RectTransform), typeof(Image), typeof(Button), typeof(LayoutElement));
        go.transform.SetParent(row, false);
        var img = go.GetComponent<Image>();
        if (style != null) AdaptiveUi.CopyImageStyle(style, img);
        else img.color = new Color(0.85f, 0.85f, 0.85f, 1f);
        button = go.GetComponent<Button>();
        button.targetGraphic = img;
        button.onClick.AddListener(onClick);
        var le = go.GetComponent<LayoutElement>();
        le.preferredWidth = width; le.minWidth = 0f; le.flexibleWidth = flex;

        var textGo = new GameObject("Label", typeof(RectTransform), typeof(TextMeshProUGUI));
        textGo.transform.SetParent(go.transform, false);
        var t = textGo.GetComponent<TextMeshProUGUI>();
        if (font != null) t.font = font;
        t.text = label;
        t.color = Color.black;
        t.alignment = TextAlignmentOptions.Center;
        t.raycastTarget = false;
        AdaptiveUi.StretchToParent(t.rectTransform, new Vector2(6f, 2f));
        AdaptiveUi.SetAutoSize(t, 12f, 22f, wrap: false);
        return img;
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

    /// <summary>
    /// One-time runtime fixes for the scene-authored canvas: fixed-size button labels,
    /// a status "dot" stretched into a bar, a readout squeezed beside the status text,
    /// and a fixed 200 px device list that neither scrolled nor resized.
    /// </summary>
    private void ConfigureLayout()
    {
        if (_layoutConfigured) return;
        _layoutConfigured = true;

        AdaptiveUi.FitButtonLabels(transform, 24f);
        SetPreferredWidth(actionButton, 140f);
        if (sendInputField != null) sendInputField.pointSize = 24f;

        ConfigureStatusBanner();
        ConfigureDeviceList();
        BuildAssignRow();

        // Only the log may absorb spare height. Rows whose layout group force-expands
        // height count as flexible, so with a short device list the bottom bar ballooned.
        Transform panel = logScrollRect != null ? logScrollRect.transform.parent : null;
        if (panel != null)
        {
            foreach (Transform child in panel)
            {
                if (child == logScrollRect.transform) continue;
                LayoutElement layout = AdaptiveUi.GetOrAdd<LayoutElement>(child.gameObject);
                if (!layout.ignoreLayout) layout.flexibleHeight = 0f;
            }
        }
    }

    private void ConfigureStatusBanner()
    {
        if (statusDot != null)
        {
            // The dot has no sprite, so preserveAspect cannot help; size it explicitly
            // and centre the row instead of stretching children to the banner height.
            var banner = statusDot.transform.parent.GetComponent<HorizontalLayoutGroup>();
            if (banner != null)
            {
                banner.childForceExpandHeight = false;
                banner.childAlignment = TextAnchor.MiddleLeft;
            }
            LayoutElement dot = AdaptiveUi.GetOrAdd<LayoutElement>(statusDot.gameObject);
            dot.minWidth = dot.preferredWidth = 20f;
            dot.minHeight = dot.preferredHeight = 20f;
        }

        if (statusLabel != null)
            AdaptiveUi.SetAutoSize(statusLabel, 14f, 24f, wrap: false);

        // The scene has the sensor readout next to the status text and the data rate alone
        // in a second banner. A full readout ("flex: 45.0°, force: 1.2N, vel: 3.0°/s")
        // squeezed the status label, so it moves into the second banner beside the rate.
        Transform detail = dataRateLabel != null ? dataRateLabel.transform.parent : null;
        if (sensorReadoutLabel != null && detail != null &&
            sensorReadoutLabel.transform.parent != detail &&
            detail.GetComponent<HorizontalLayoutGroup>() != null)
        {
            sensorReadoutLabel.transform.SetParent(detail, false);
            sensorReadoutLabel.transform.SetAsFirstSibling();
            LayoutElement readout = AdaptiveUi.GetOrAdd<LayoutElement>(sensorReadoutLabel.gameObject);
            readout.minWidth = 0f;
            readout.preferredWidth = 0f;
            readout.flexibleWidth = 1f;
            sensorReadoutLabel.alignment = TextAlignmentOptions.MidlineLeft;

            LayoutElement rate = AdaptiveUi.GetOrAdd<LayoutElement>(dataRateLabel.gameObject);
            rate.minWidth = rate.preferredWidth = 220f;
            rate.flexibleWidth = 0f;
            dataRateLabel.alignment = TextAlignmentOptions.MidlineRight;
            AdaptiveUi.SetAutoSize(dataRateLabel, 12f, 18f, wrap: false);

            _detailBanner = detail.gameObject;
        }

        if (sensorReadoutLabel != null)
        {
            AdaptiveUi.SetAutoSize(sensorReadoutLabel, 12f, 22f, wrap: false);
            // Pure green was barely legible on the light-grey panel.
            sensorReadoutLabel.color = new Color(0.05f, 0.45f, 0.15f);
        }
    }

    private void ConfigureDeviceList()
    {
        var content = deviceListContainer as RectTransform;
        if (content == null || content.parent == null) return;

        // Authoring placeholders (DeviceRow_SAMPLE_EDIT_ME) looked like a real device
        // with a Connect button that did nothing.
        for (int i = 0; i < content.childCount; i++)
            content.GetChild(i).gameObject.SetActive(false);

        // Wrap the container in a ScrollRect that takes its slot in the panel layout.
        var root = new GameObject("DeviceList", typeof(RectTransform), typeof(Image),
            typeof(ScrollRect), typeof(LayoutElement));
        root.transform.SetParent(content.parent, false);
        root.transform.SetSiblingIndex(content.GetSiblingIndex());

        Image background = root.GetComponent<Image>();
        Image logBackground = logScrollRect != null && logScrollRect.viewport != null
            ? logScrollRect.viewport.GetComponent<Image>() : null;
        if (logBackground == null && logScrollRect != null && logScrollRect.transform.childCount > 0)
            logBackground = logScrollRect.transform.GetChild(0).GetComponent<Image>();
        AdaptiveUi.CopyImageStyle(logBackground, background);
        background.color = new Color(0f, 0f, 0f, 0.18f);

        var viewport = new GameObject("Viewport", typeof(RectTransform), typeof(RectMask2D));
        var viewportRect = (RectTransform)viewport.transform;
        viewportRect.SetParent(root.transform, false);
        AdaptiveUi.StretchToParent(viewportRect, Vector2.zero);

        content.SetParent(viewportRect, false);
        content.anchorMin = new Vector2(0f, 1f);
        content.anchorMax = new Vector2(1f, 1f);
        content.pivot = new Vector2(0.5f, 1f);
        content.anchoredPosition = Vector2.zero;
        content.sizeDelta = Vector2.zero;

        // Its fixed 200 px LayoutElement would outrank the ContentSizeFitter.
        LayoutElement fixedHeight = content.GetComponent<LayoutElement>();
        if (fixedHeight != null) fixedHeight.enabled = false;

        VerticalLayoutGroup list = AdaptiveUi.GetOrAdd<VerticalLayoutGroup>(content.gameObject);
        list.childControlWidth = true;
        list.childControlHeight = true;
        list.childForceExpandWidth = true;
        list.childForceExpandHeight = false;
        list.spacing = DeviceListSpacing;
        list.padding = new RectOffset(DeviceListPadding, DeviceListPadding, DeviceListPadding, DeviceListPadding);

        ContentSizeFitter fitter = AdaptiveUi.GetOrAdd<ContentSizeFitter>(content.gameObject);
        fitter.horizontalFit = ContentSizeFitter.FitMode.Unconstrained;
        fitter.verticalFit = ContentSizeFitter.FitMode.PreferredSize;

        var scroll = root.GetComponent<ScrollRect>();
        scroll.viewport = viewportRect;
        scroll.content = content;
        scroll.horizontal = false;
        scroll.vertical = true;
        scroll.movementType = ScrollRect.MovementType.Clamped;
        scroll.scrollSensitivity = 30f;

        _deviceListLayout = root.GetComponent<LayoutElement>();
        _deviceListLayout.flexibleHeight = 0f;
        _deviceListRoot = root;

        // Empty-state hint, sized like one row.
        var empty = new GameObject("EmptyLabel", typeof(RectTransform), typeof(TextMeshProUGUI), typeof(LayoutElement));
        empty.transform.SetParent(content, false);
        _deviceListEmptyLabel = empty.GetComponent<TextMeshProUGUI>();
        if (statusLabel != null) _deviceListEmptyLabel.font = statusLabel.font;
        _deviceListEmptyLabel.fontSize = 20f;
        _deviceListEmptyLabel.color = new Color(1f, 1f, 1f, 0.75f);
        _deviceListEmptyLabel.alignment = TextAlignmentOptions.Center;
        _deviceListEmptyLabel.textWrappingMode = TextWrappingModes.Normal;
        _deviceListEmptyLabel.raycastTarget = false;
        empty.GetComponent<LayoutElement>().minHeight = DeviceRowHeight();
    }

    /// <summary>List height follows the device count, up to maxVisibleDeviceRows, then scrolls.</summary>
    private void ResizeDeviceList(int deviceCount)
    {
        if (_deviceListLayout == null) return;
        int visibleRows = Mathf.Clamp(deviceCount, 1, Mathf.Max(1, maxDeviceRows));
        float height = 2f * DeviceListPadding + visibleRows * DeviceRowHeight() +
                       (visibleRows - 1) * DeviceListSpacing;
        _deviceListLayout.minHeight = height;
        _deviceListLayout.preferredHeight = height;
    }

    private float DeviceRowHeight()
    {
        if (deviceRowHeight > 0f) return deviceRowHeight;
        if (deviceRowPrefab == null) return 60f;
        LayoutElement layout = deviceRowPrefab.GetComponent<LayoutElement>();
        if (layout != null && layout.preferredHeight > 0f) return layout.preferredHeight;
        var rect = deviceRowPrefab.transform as RectTransform;
        return rect != null && rect.sizeDelta.y > 0f ? rect.sizeDelta.y : 60f;
    }

    private static void SetPreferredWidth(Button button, float width)
    {
        if (button == null) return;
        LayoutElement layout = AdaptiveUi.GetOrAdd<LayoutElement>(button.gameObject);
        layout.preferredWidth = width;
    }

    private static bool IsUnnamed(string deviceName) =>
        string.IsNullOrEmpty(deviceName) || deviceName == "Unknown Device";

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
        // The scene's stretched Content kept a 43 px horizontal inset and offset, which
        // pushed the text right of centre and wasted a fifth of the width.
        content.sizeDelta = new Vector2(0f, content.sizeDelta.y);
        content.anchoredPosition = new Vector2(0f, content.anchoredPosition.y);
        VerticalLayoutGroup contentLayout = content.GetComponent<VerticalLayoutGroup>();
        if (contentLayout != null) contentLayout.padding = new RectOffset(10, 10, 8, 8);

        logText.fontSize = logFontSize;
        logText.enableAutoSizing = false;
        logText.textWrappingMode = TextWrappingModes.Normal;
        logText.alignment = TextAlignmentOptions.TopLeft;
        logScrollRect.movementType = ScrollRect.MovementType.Clamped;
        logScrollRect.scrollSensitivity = 30f;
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

    // Searched at any depth: the device row groups name/address in an Info column.
    private static void FitRowText(TMP_Text text, float min, float max)
    {
        if (text == null) return;
        text.textWrappingMode = TextWrappingModes.NoWrap;
        text.overflowMode = TextOverflowModes.Ellipsis;
        text.enableAutoSizing = true;
        text.fontSizeMin = min;
        text.fontSizeMax = max;
        text.margin = Vector4.zero;
        text.verticalAlignment = VerticalAlignmentOptions.Middle;
    }

    private static TMP_Text FindChildText(Transform parent, string childName)
    {
        Transform child = FindDeep(parent, childName);
        return child != null ? child.GetComponent<TMP_Text>() : null;
    }

    private static Button FindChildButton(Transform parent, string childName)
    {
        Transform child = FindDeep(parent, childName);
        return child != null ? child.GetComponent<Button>() : null;
    }

    private static Transform FindDeep(Transform parent, string childName)
    {
        for (int i = 0; i < parent.childCount; i++)
        {
            Transform child = parent.GetChild(i);
            if (child.name == childName) return child;
            Transform nested = FindDeep(child, childName);
            if (nested != null) return nested;
        }
        return null;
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
