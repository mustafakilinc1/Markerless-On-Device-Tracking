using UnityEngine;
using UnityEngine.UI;
using TMPro;

namespace Tracking
{
    /// <summary>
    /// Runtime on/off switch for the detector's real-data capture, driven by a UI button.
    ///
    /// Capture writes a de-normalized 192x192 crop (GPU readback + PNG encode + disk write)
    /// every capture interval, which costs real frame time on-device. It is a data-collection
    /// tool, not part of tracking, so it stays off unless someone is actively gathering a
    /// fine-tune set — this button is how you turn it on without a rebuild.
    ///
    /// Same wiring pattern as <see cref="TrackingDebugVisualizer"/>: a serialized Button plus
    /// a label that reflects the current state.
    /// </summary>
    public class CaptureToggleUI : MonoBehaviour
    {
        [Header("References")]
        [Tooltip("Detector that owns the capture. Found automatically if left empty.")]
        [SerializeField] private ForearmKeypointDetector forearmDetector;

        [Header("Toggle Button")]
        [Tooltip("UI Button that toggles real-data capture (the Capture button on the CalibrationCanvas).")]
        [SerializeField] private Button toggleButton;
        [Tooltip("Label on the toggle button — updated to reflect the current state and capture count.")]
        [SerializeField] private TMP_Text toggleButtonLabel;

        [Header("State")]
        [Tooltip("Capture off on start; toggled via the button. Leave false so a normal session pays nothing.")]
        [SerializeField] private bool captureOnStart;

        [Tooltip("How often the button label refreshes its capture counter (seconds).")]
        [SerializeField] private float labelRefreshInterval = 0.5f;

        [Header("Dataset Calibration Controls")]
        [Tooltip("Clone the existing styled Capture button at runtime for BLE calibration and FK alignment verification. " +
                 "Runtime creation avoids rewriting unrelated layout-driven RectTransforms in the shipped Unity 6 scene.")]
        [SerializeField] private bool createCalibrationControls = true;

        private float _lastLabelRefresh;

        // ── Public API ──────────────────────────────────────────

        public bool CaptureEnabled
        {
            get => forearmDetector != null && forearmDetector.CaptureEnabled;
            set
            {
                if (forearmDetector != null) forearmDetector.CaptureEnabled = value;
                RefreshLabel();
            }
        }

        public void ToggleCapture()
        {
            CaptureEnabled = !CaptureEnabled;
            Debug.Log($"[CaptureToggle] Real-data capture → {CaptureEnabled}");
        }

        // ── Lifecycle ───────────────────────────────────────────

        private void Awake()
        {
            if (forearmDetector == null)
                forearmDetector = FindFirstObjectByType<ForearmKeypointDetector>();
        }

        private void Start()
        {
            if (createCalibrationControls)
                EnsureCalibrationControls();

            if (toggleButton != null)
                toggleButton.onClick.AddListener(ToggleCapture);

            // Apply initial state (detector flag + button label).
            CaptureEnabled = captureOnStart;
        }

        private void OnDestroy()
        {
            if (toggleButton != null)
                toggleButton.onClick.RemoveListener(ToggleCapture);
        }

        private void Update()
        {
            // Only the counter changes while capturing, so refresh lazily.
            if (!CaptureEnabled) return;
            if (Time.unscaledTime - _lastLabelRefresh < labelRefreshInterval) return;
            RefreshLabel();
        }

        // ── Internals ───────────────────────────────────────────

        private void EnsureCalibrationControls()
        {
            if (toggleButton == null || toggleButton.transform.parent == null)
            {
                Debug.LogWarning("[CaptureToggle] Cannot create calibration controls: Capture button/template is missing.");
                return;
            }

            Transform panel = toggleButton.transform.parent;
            int captureIndex = toggleButton.transform.GetSiblingIndex();
            int createdCount = 0;

            Button EnsureButton(string objectName, string initialLabel, int siblingIndex)
            {
                Transform existing = panel.Find(objectName);
                GameObject buttonObject;
                if (existing != null)
                {
                    buttonObject = existing.gameObject;
                }
                else
                {
                    buttonObject = Instantiate(toggleButton.gameObject, panel);
                    buttonObject.name = objectName;
                    createdCount++;

                    // The template's runtime listener is added after this clone, but
                    // clear any persistent authoring listeners defensively.
                    Button cloned = buttonObject.GetComponent<Button>();
                    if (cloned != null) cloned.onClick = new Button.ButtonClickedEvent();
                }

                buttonObject.transform.SetSiblingIndex(Mathf.Clamp(siblingIndex, 0, panel.childCount - 1));
                TMP_Text label = buttonObject.GetComponentInChildren<TMP_Text>(true);
                if (label != null) label.text = initialLabel;
                return buttonObject.GetComponent<Button>();
            }

            Transform EnsureRow(string objectName, int siblingIndex)
            {
                Transform existing = panel.Find(objectName);
                if (existing != null)
                {
                    existing.SetSiblingIndex(Mathf.Clamp(siblingIndex, 0, panel.childCount - 1));
                    return existing;
                }

                var rowObject = new GameObject(objectName, typeof(RectTransform),
                    typeof(HorizontalLayoutGroup), typeof(LayoutElement));
                rowObject.transform.SetParent(panel, false);
                rowObject.transform.SetSiblingIndex(Mathf.Clamp(siblingIndex, 0, panel.childCount - 1));
                var rowLayout = rowObject.GetComponent<HorizontalLayoutGroup>();
                rowLayout.spacing = 4f;
                rowLayout.childControlWidth = true;
                rowLayout.childForceExpandWidth = true;
                LayoutElement templateLayout = toggleButton.GetComponent<LayoutElement>();
                rowObject.GetComponent<LayoutElement>().preferredHeight =
                    templateLayout != null && templateLayout.preferredHeight > 0f
                        ? templateLayout.preferredHeight : 40f;
                createdCount++;
                return rowObject.transform;
            }

            Button EnsureRowButton(Transform row, string objectName, string labelText)
            {
                Transform existing = row.Find(objectName);
                GameObject buttonObject = existing != null
                    ? existing.gameObject : Instantiate(toggleButton.gameObject, row);
                buttonObject.name = objectName;
                Button button = buttonObject.GetComponent<Button>();
                if (button != null) button.onClick = new Button.ButtonClickedEvent();
                TMP_Text label = buttonObject.GetComponentInChildren<TMP_Text>(true);
                if (label != null) label.text = labelText;
                LayoutElement layout = buttonObject.GetComponent<LayoutElement>();
                if (layout != null) layout.flexibleWidth = 1f;
                return button;
            }

            TMP_Text EnsureMonitor(string objectName, int siblingIndex)
            {
                Transform existing = panel.Find(objectName);
                GameObject monitorObject;
                if (existing != null)
                {
                    monitorObject = existing.gameObject;
                }
                else
                {
                    monitorObject = Instantiate(toggleButton.gameObject, panel);
                    monitorObject.name = objectName;
                    createdCount += 4;
                }

                monitorObject.transform.SetSiblingIndex(
                    Mathf.Clamp(siblingIndex, 0, panel.childCount - 1));
                Button button = monitorObject.GetComponent<Button>();
                if (button != null)
                {
                    button.onClick = new Button.ButtonClickedEvent();
                    button.enabled = false;
                }

                LayoutElement templateLayout = toggleButton.GetComponent<LayoutElement>();
                float rowHeight = templateLayout != null && templateLayout.preferredHeight > 0f
                    ? templateLayout.preferredHeight : 40f;
                LayoutElement monitorLayout = monitorObject.GetComponent<LayoutElement>();
                if (monitorLayout != null) monitorLayout.preferredHeight = rowHeight * 4f;

                TMP_Text label = monitorObject.GetComponentInChildren<TMP_Text>(true);
                if (label != null)
                {
                    label.text = "VISION CALIBRATION\nWaiting...";
                    label.alignment = TextAlignmentOptions.TopLeft;
                    label.enableWordWrapping = true;
                    label.overflowMode = TextOverflowModes.Overflow;
                    label.fontSize = Mathf.Min(label.fontSize, 18f);
                }
                return label;
            }

            Transform offsetRow = EnsureRow("BLE Offset Row", captureIndex);
            Button setReferenceButton = EnsureRowButton(offsetRow, "Set BLE Reference", "Set Ref");
            Button minusFiveButton = EnsureRowButton(offsetRow, "BLE Nudge -5", "−5°");
            Button minusOneButton = EnsureRowButton(offsetRow, "BLE Nudge -1", "−1°");
            Button plusOneButton = EnsureRowButton(offsetRow, "BLE Nudge +1", "+1°");
            Button plusFiveButton = EnsureRowButton(offsetRow, "BLE Nudge +5", "+5°");

            Button calibrateButton = EnsureButton("Calibrate BLE", "Calibrate BLE", captureIndex + 1);
            Button flipButton = EnsureButton("Flip BLE Direction", "Flip Direction (inverted)", captureIndex + 2);
            Button previewButton = EnsureButton("FK Preview", "Show FK Preview", captureIndex + 3);
            Button splatVisibilityButton = EnsureButton(
                "3DGS Visibility", "Hide 3DGS Model", captureIndex + 4);
            Button confirmButton = EnsureButton("Confirm Alignment", "Confirm Alignment", captureIndex + 5);
            Button visionCalibrationButton = EnsureButton(
                "Calibrate Vision", "Calibrate Vision (90s + 30s)", captureIndex + 6);
            TMP_Text visionCalibrationMonitor = EnsureMonitor(
                "Vision Calibration Monitor", captureIndex + 7);
            toggleButton.transform.SetSiblingIndex(panel.childCount - 1);

            if (createdCount > 0 && panel is RectTransform panelRect)
            {
                LayoutElement templateLayout = toggleButton.GetComponent<LayoutElement>();
                VerticalLayoutGroup layout = panel.GetComponent<VerticalLayoutGroup>();
                float buttonHeight = templateLayout != null && templateLayout.preferredHeight > 0f
                    ? templateLayout.preferredHeight
                    : 40f;
                float spacing = layout != null ? layout.spacing : 0f;
                panelRect.sizeDelta += Vector2.up * createdCount * (buttonHeight + spacing);
            }

            TelemetrySplatAvatarController telemetry =
                FindFirstObjectByType<TelemetrySplatAvatarController>();
            BleRangeCalibrator calibrator = GetComponent<BleRangeCalibrator>();
            if (calibrator == null) calibrator = gameObject.AddComponent<BleRangeCalibrator>();
            calibrator.Configure(
                telemetry,
                calibrateButton,
                calibrateButton != null ? calibrateButton.GetComponentInChildren<TMP_Text>(true) : null,
                flipButton,
                flipButton != null ? flipButton.GetComponentInChildren<TMP_Text>(true) : null);

            BleOffsetNudgeUI nudgeUi = GetComponent<BleOffsetNudgeUI>();
            if (nudgeUi == null) nudgeUi = gameObject.AddComponent<BleOffsetNudgeUI>();
            nudgeUi.Configure(calibrator, setReferenceButton, minusFiveButton,
                minusOneButton, plusOneButton, plusFiveButton);

            VisionBleCalibrator visionCalibrator = GetComponent<VisionBleCalibrator>();
            if (visionCalibrator == null)
                visionCalibrator = gameObject.AddComponent<VisionBleCalibrator>();
            visionCalibrator.Configure(
                visionCalibrationButton,
                visionCalibrationButton != null
                    ? visionCalibrationButton.GetComponentInChildren<TMP_Text>(true) : null);

            VisionCalibrationLogMonitor calibrationMonitor =
                GetComponent<VisionCalibrationLogMonitor>();
            if (calibrationMonitor == null)
                calibrationMonitor = gameObject.AddComponent<VisionCalibrationLogMonitor>();
            calibrationMonitor.Configure(visionCalibrator, visionCalibrationMonitor);

            ForearmAlignmentVerifier verifier = GetComponent<ForearmAlignmentVerifier>();
            if (verifier == null) verifier = gameObject.AddComponent<ForearmAlignmentVerifier>();
            verifier.Configure(
                forearmDetector,
                previewButton,
                previewButton != null ? previewButton.GetComponentInChildren<TMP_Text>(true) : null,
                confirmButton,
                confirmButton != null ? confirmButton.GetComponentInChildren<TMP_Text>(true) : null);

            // Keep GaussianSplatRenderer enabled while hidden. Disabling it releases
            // the GPU buffers used elsewhere by the tracking/FK pipeline.
            SplatPoseOptimizer optimizer = FindFirstObjectByType<SplatPoseOptimizer>();
            Transform splatRoot = optimizer != null ? optimizer.baseTransform : null;
            if (splatRoot == null)
            {
                GameObject fallbackRoot = GameObject.Find("GaussianSplatArm");
                if (fallbackRoot != null) splatRoot = fallbackRoot.transform;
            }

            GaussianSplatVisibilityToggle visibilityToggle =
                GetComponent<GaussianSplatVisibilityToggle>();
            if (visibilityToggle == null)
                visibilityToggle = gameObject.AddComponent<GaussianSplatVisibilityToggle>();
            visibilityToggle.Configure(
                splatRoot,
                splatVisibilityButton,
                splatVisibilityButton != null
                    ? splatVisibilityButton.GetComponentInChildren<TMP_Text>(true)
                    : null);

            Debug.Log("[CaptureToggle] Created BLE/vision calibration, FK alignment, and 3DGS visibility controls from the Capture button style.");
        }

        private void RefreshLabel()
        {
            _lastLabelRefresh = Time.unscaledTime;
            if (toggleButtonLabel == null) return;

            if (forearmDetector == null)
            {
                toggleButtonLabel.text = "Capture (no detector)";
                return;
            }

            if (!forearmDetector.CaptureEnabled)
            {
                // Surfaced before capture starts, because frames taken without a confirmed
                // alignment are saved unlabeled — better to know now than after a session.
                toggleButtonLabel.text = forearmDetector.AlignmentConfirmed
                    ? "Start Capture"
                    : "Start Capture (UNALIGNED)";
                return;
            }

            if (forearmDetector.FullFrameCaptureEnabled)
            {
                if (forearmDetector.FullFrameBudgetExhausted)
                {
                    toggleButtonLabel.text = "Stop Capture (DISK BUDGET REACHED)";
                    return;
                }

                float mb = forearmDetector.FullFrameBytesWritten / (1024f * 1024f);
                string size = mb >= 1024f ? $"{mb / 1024f:F1} GB" : $"{mb:F0} MB";
                int dropped = forearmDetector.FullFrameDroppedCount;

                toggleButtonLabel.text =
                    $"Stop Capture  {forearmDetector.FullFrameSavedCount} saved | " +
                    $"{forearmDetector.FullFrameLabeledCount} labeled" +
                    (dropped > 0 ? $" | {dropped} dropped" : "") +
                    $" | {size}";
                return;
            }

            int goal = forearmDetector.CaptureGoal;
            int labeled = forearmDetector.RealLabeledCount;
            toggleButtonLabel.text = goal > 0
                ? $"Stop Capture ({labeled}/{goal})"
                : $"Stop Capture ({labeled})";
        }
    }
}
