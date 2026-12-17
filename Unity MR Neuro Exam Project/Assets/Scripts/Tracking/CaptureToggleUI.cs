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

        [Tooltip("Gap (canvas units) between the main calibration panel and the tools column created to its left.")]
        [SerializeField] private float toolsPanelGap = 20f;

        private const string ToolsPanelName = "Calibration Tools Panel";
        private const float MonitorFontSize = 16f;

        private float _lastLabelRefresh;
        private TMP_Text _coverageMonitor;
        private GameObject _coverageMonitorRoot;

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
            // Throttled, and also while idle: the idle label reflects Confirm Alignment,
            // which is pressed on another button. Refreshing only while capturing left it
            // reading "(UNALIGNED)" after a successful confirmation.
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

            // The main panel already holds the six offset sliders and the tracking buttons;
            // stacking these tools under it made one ~1.5 m tall panel. They get their own
            // column instead, and both columns size to their content.
            var mainPanel = toggleButton.transform.parent as RectTransform;
            if (mainPanel == null) return;
            AdaptiveUi.FitPanelHeight(mainPanel);
            RectTransform panel = EnsureToolsPanel(mainPanel);

            LayoutElement templateLayout = toggleButton.GetComponent<LayoutElement>();
            float rowHeight = templateLayout != null && templateLayout.preferredHeight > 0f
                ? templateLayout.preferredHeight : 40f;
            VerticalLayoutGroup panelLayout = panel.GetComponent<VerticalLayoutGroup>();
            float rowSpacing = panelLayout != null ? panelLayout.spacing : 10f;

            Button CreateButton(Transform parent, string objectName, string labelText)
            {
                GameObject buttonObject = Instantiate(toggleButton.gameObject, parent);
                buttonObject.name = objectName;
                // The template's runtime listener is added after this clone, but clear any
                // persistent authoring listeners defensively.
                Button button = buttonObject.GetComponent<Button>();
                if (button != null) button.onClick = new Button.ButtonClickedEvent();
                TMP_Text label = buttonObject.GetComponentInChildren<TMP_Text>(true);
                if (label != null) label.text = labelText;
                LayoutElement layout = buttonObject.GetComponent<LayoutElement>();
                if (layout != null) layout.flexibleWidth = 1f;
                return button;
            }

            Transform CreateRow(string objectName, float spacing) =>
                AdaptiveUi.CreateRow(panel, objectName, rowHeight, spacing);

            TMP_Text CreateMonitor(string objectName, string initialText)
            {
                TMP_Text text = AdaptiveUi.CreateTextBlock(panel, objectName,
                    toggleButton.GetComponent<Image>(), toggleButtonLabel, MonitorFontSize);
                text.text = initialText;
                return text;
            }

            Transform offsetRow = CreateRow("BLE Offset Row", 4f);
            Button setReferenceButton = CreateButton(offsetRow, "Set BLE Reference", "Set Ref");
            Button minusFiveButton = CreateButton(offsetRow, "BLE Nudge -5", "−5°");
            Button minusOneButton = CreateButton(offsetRow, "BLE Nudge -1", "−1°");
            Button plusOneButton = CreateButton(offsetRow, "BLE Nudge +1", "+1°");
            Button plusFiveButton = CreateButton(offsetRow, "BLE Nudge +5", "+5°");

            Transform bleRow = CreateRow("BLE Calibration Row", rowSpacing);
            Button calibrateButton = CreateButton(bleRow, "Calibrate BLE", "Calibrate BLE");
            Button flipButton = CreateButton(bleRow, "Flip BLE Direction", "Flip Direction (inverted)");

            Button sweepCalibrateButton = CreateButton(panel, "Sweep Calibrate", "Sweep Calibrate");

            Transform alignmentRow = CreateRow("Alignment Row", rowSpacing);
            Button previewButton = CreateButton(alignmentRow, "FK Preview", "Show FK Preview");
            Button confirmButton = CreateButton(alignmentRow, "Confirm Alignment", "Confirm Alignment");

            // Opacity sliders (0 % hidden … 100 % as authored), styled from the main panel's
            // "Label | Slider | Value" rows. Only scenes with a virtual patient get its slider.
            Transform sliderTemplate = FindSliderRowTemplate(mainPanel);
            (Slider slider, TMP_Text value) CreateSliderRow(string objectName, string caption,
                Transform parent = null)
            {
                if (sliderTemplate == null) return (null, null);
                GameObject row = Instantiate(sliderTemplate.gameObject, parent != null ? parent : panel);
                row.name = objectName;
                Slider slider = row.GetComponentInChildren<Slider>(true);
                slider.onValueChanged = new Slider.SliderEvent();
                TMP_Text label = null, value = null;
                foreach (TMP_Text text in row.GetComponentsInChildren<TMP_Text>(true))
                {
                    if (text.transform.parent != row.transform) continue;   // slider internals
                    if (text.transform.GetSiblingIndex() < slider.transform.GetSiblingIndex()) label = text;
                    else value = text;
                }
                if (label != null) label.text = caption;
                return (slider, value);
            }
            var splatOpacity = CreateSliderRow("3DGS Opacity Row", "3DGS");
            // Leg robot (LimbRig limb==Leg): its own opacity slider, so the leg splat can be shown
            // while positioning it and hidden afterwards for performance.
            LimbRig legRigForUi = LimbRigManager.Instance != null ? LimbRigManager.Instance.legRig : null;
            var legSplatOpacity = legRigForUi != null
                ? CreateSliderRow("Leg 3DGS Opacity Row", "Leg 3DGS") : (null, null);
            SplatArmAvatarFollower avatar = FindFirstObjectByType<SplatArmAvatarFollower>();
            if (sliderTemplate == null)
                Debug.LogWarning("[CaptureToggle] No slider row on the main panel to style the opacity sliders from.");

            // Patient controls live on the world-space panel that holds the Immersion Level
            // slider: opacity above it, condition / severity / look below it. Scenes without
            // that panel fall back to the tools column. Then the elicited ankle signs,
            // patient's left/right: they move the avatar's legs, so they only exist when the
            // legs aren't held by the static leg trainer robot.
            Slider avatarOpacitySlider = null, severitySlider = null;
            TMP_Text avatarOpacityValue = null, severityValue = null;
            Button[] conditionButtons = null;
            Button lookButton = null, soundButton = null;
            PatientAppearance appearance = null;
            RectTransform patientTopPanel = null, patientBottomPanel = null;
            Button reflexLeft = null, reflexRight = null, clonusLeft = null, clonusRight = null;
            VirtualPatientBehaviour patient = null;
            if (avatar != null)
            {
                // Added at runtime like the other avatar tools; add it to the avatar in the
                // scene to tune the condition profiles.
                patient = avatar.GetComponent<VirtualPatientBehaviour>();
                if (patient == null) patient = avatar.gameObject.AddComponent<VirtualPatientBehaviour>();
                appearance = avatar.GetComponent<PatientAppearance>();
                if (appearance == null) appearance = avatar.gameObject.AddComponent<PatientAppearance>();

                if (!TryCreateImmersionPatientPanels(out patientTopPanel, out patientBottomPanel))
                {
                    Debug.LogWarning("[CaptureToggle] No Immersion Level panel found; patient controls go on the tools column.");
                    patientTopPanel = patientBottomPanel = panel;
                }

                var avatarOpacity = CreateSliderRow("Patient Opacity Row", "Patient", patientTopPanel);
                avatarOpacitySlider = avatarOpacity.slider;
                avatarOpacityValue = avatarOpacity.value;

                Transform conditionRow = AdaptiveUi.CreateRow(patientBottomPanel, "Patient Condition Row", rowHeight, 4f);
                conditionButtons = new[]
                {
                    CreateButton(conditionRow, "Patient Healthy", "Healthy"),
                    CreateButton(conditionRow, "Patient Spasticity", "Spastic (MS)"),
                    CreateButton(conditionRow, "Patient Rigidity", "Cogwheel (PD)"),
                };
                var severity = CreateSliderRow("Patient Severity Row", "Severity", patientBottomPanel);
                severitySlider = severity.slider;
                severityValue = severity.value;
                Transform lookSoundRow = AdaptiveUi.CreateRow(patientBottomPanel, "Patient Look Sound Row", rowHeight, 4f);
                lookButton = CreateButton(lookSoundRow, "Patient Look", "Look");
                soundButton = CreateButton(lookSoundRow, "Patient Sound", "Sound");

                if (patient.animateLegs)
                {
                    Transform ankleRow = CreateRow("Ankle Test Row", 4f);
                    reflexLeft = CreateButton(ankleRow, "Ankle Reflex L", "Reflex L");
                    reflexRight = CreateButton(ankleRow, "Ankle Reflex R", "Reflex R");
                    clonusLeft = CreateButton(ankleRow, "Ankle Clonus L", "Clonus L");
                    clonusRight = CreateButton(ankleRow, "Ankle Clonus R", "Clonus R");
                }
            }

            // Teacher / Quest 3 student model switch (ForearmKeypointDetector.SwitchableModels).
            // Arm / leg tracking switch (LimbRigManager): one vision model + one BLE link at a time.
            Button limbSwitchButton = legRigForUi != null
                ? CreateButton(panel, "Limb Switch", "Track: Arm") : null;
            Button modelSwitchButton = CreateButton(panel, "Model Switch", "Model: ft_016");
            TMP_Text latencyMonitor = CreateMonitor("Latency Monitor", "<b>LATENCY</b>\nWaiting for detections...");
            Button bleLeadButton = CreateButton(panel, "BLE Lead Toggle", "BLE Lead: Off");
            Button visionCalibrationButton = CreateButton(panel, "Calibrate Vision", "Calibrate Vision (90s + 30s)");
            TMP_Text visionCalibrationMonitor = CreateMonitor(
                "Vision Calibration Monitor", "VISION CALIBRATION\nWaiting...");
            _coverageMonitor = CreateMonitor("Capture Coverage Monitor",
                "<b>CAPTURE COVERAGE</b>\nStarts filling when labeled frames are captured.");
            _coverageMonitorRoot = _coverageMonitor.transform.parent.gameObject;

            // Capture is the column's primary action, so it closes the column.
            toggleButton.transform.SetParent(panel, false);
            toggleButton.transform.SetAsLastSibling();

            AdaptiveUi.FitButtonLabels(mainPanel);
            AdaptiveUi.FitButtonLabels(panel);
            AdaptiveUi.FitSliderRows(panel);
            if (patientTopPanel != null && patientTopPanel != panel)
            {
                AdaptiveUi.FitButtonLabels(patientTopPanel);
                AdaptiveUi.FitSliderRows(patientTopPanel);
                AdaptiveUi.FitButtonLabels(patientBottomPanel);
                AdaptiveUi.FitSliderRows(patientBottomPanel);
            }

            TelemetrySplatAvatarController telemetry = TelemetrySplatAvatarController.Active;
            BleRangeCalibrator calibrator = GetComponent<BleRangeCalibrator>();
            if (calibrator == null) calibrator = gameObject.AddComponent<BleRangeCalibrator>();
            calibrator.Configure(
                telemetry,
                calibrateButton,
                calibrateButton != null ? calibrateButton.GetComponentInChildren<TMP_Text>(true) : null,
                flipButton,
                flipButton != null ? flipButton.GetComponentInChildren<TMP_Text>(true) : null);

            VisionSweepCalibrator sweepCalibrator = GetComponent<VisionSweepCalibrator>();
            if (sweepCalibrator == null) sweepCalibrator = gameObject.AddComponent<VisionSweepCalibrator>();
            sweepCalibrator.Configure(sweepCalibrateButton,
                sweepCalibrateButton != null ? sweepCalibrateButton.GetComponentInChildren<TMP_Text>(true) : null);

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

            if (limbSwitchButton != null)
            {
                Tracking.LimbSwitchUI limbSwitch = GetComponent<Tracking.LimbSwitchUI>();
                if (limbSwitch == null) limbSwitch = gameObject.AddComponent<Tracking.LimbSwitchUI>();
                limbSwitch.Configure(limbSwitchButton, limbSwitchButton.GetComponentInChildren<TMP_Text>(true));
            }

            ModelSwitchUI modelSwitch = GetComponent<ModelSwitchUI>();
            if (modelSwitch == null) modelSwitch = gameObject.AddComponent<ModelSwitchUI>();
            modelSwitch.Configure(modelSwitchButton,
                modelSwitchButton != null ? modelSwitchButton.GetComponentInChildren<TMP_Text>(true) : null,
                latencyMonitor);

            BleLeadToggleUI bleLead = GetComponent<BleLeadToggleUI>();
            if (bleLead == null) bleLead = gameObject.AddComponent<BleLeadToggleUI>();
            bleLead.Configure(bleLeadButton,
                bleLeadButton != null ? bleLeadButton.GetComponentInChildren<TMP_Text>(true) : null);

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

            // The slider disables the GaussianSplatRenderers at 0 %, which frees their GPU
            // buffers. Only the DenseGPU tracking backend reads those buffers.
            // The arm slider always covers the ARM rig: the optimizer's baseTransform follows the
            // active limb, which may already be the leg here (restored at startup).
            SplatPoseOptimizer optimizer = FindFirstObjectByType<SplatPoseOptimizer>();
            Transform splatRoot = LimbRigManager.Instance != null && LimbRigManager.Instance.armRig != null
                ? LimbRigManager.Instance.armRig.Base
                : (optimizer != null ? optimizer.baseTransform : null);
            if (splatRoot == null)
            {
                GameObject fallbackRoot = GameObject.Find("GaussianSplatArm");
                if (fallbackRoot != null) splatRoot = fallbackRoot.transform;
            }

            GaussianSplatVisibilityToggle visibilityToggle =
                GaussianSplatVisibilityToggle.GetOrAdd(gameObject, "");
            visibilityToggle.Configure(splatRoot, splatOpacity.slider, splatOpacity.value);
            if (legRigForUi != null && legSplatOpacity.slider != null)
            {
                GaussianSplatVisibilityToggle legToggle = GaussianSplatVisibilityToggle.GetOrAdd(gameObject, "leg");
                legToggle.Configure(legRigForUi.Base, legSplatOpacity.slider, legSplatOpacity.value);
            }

            if (avatar != null)
            {
                AvatarVisibilityToggle avatarToggle = GetComponent<AvatarVisibilityToggle>();
                if (avatarToggle == null) avatarToggle = gameObject.AddComponent<AvatarVisibilityToggle>();
                avatarToggle.Configure(avatar.transform, avatarOpacitySlider, avatarOpacityValue);

                PatientConditionUI conditionUi = GetComponent<PatientConditionUI>();
                if (conditionUi == null) conditionUi = gameObject.AddComponent<PatientConditionUI>();
                conditionUi.Configure(patient, conditionButtons, reflexLeft, reflexRight, clonusLeft, clonusRight);
                conditionUi.ConfigureSeverity(severitySlider, severityValue);
                conditionUi.ConfigureAppearance(appearance, lookButton);
                conditionUi.ConfigureSound(soundButton);
            }

            Debug.Log("[CaptureToggle] Created BLE/vision calibration, FK alignment, 3DGS/avatar opacity and patient condition controls from the main panel's styles.");
        }

        /// <summary>Two panels on the Immersion Level canvas, styled from its panel: one hugging
        /// the panel's top edge (grows upward) and one hugging its bottom edge (grows
        /// downward). The existing panel, slider and label are not moved. Children are plain
        /// Graphics on the same world-space canvas, so they take the same GraphicRaycaster /
        /// TrackedDeviceGraphicRaycaster pointer path as the immersion slider; the canvas's
        /// PlaneSurface is infinite, so nothing clips them.</summary>
        private bool TryCreateImmersionPatientPanels(out RectTransform top, out RectTransform bottom)
        {
            top = bottom = null;
            ImmersiveModeController controller = FindFirstObjectByType<ImmersiveModeController>();
            Slider immersionSlider = controller != null ? controller.ImmersionUiSlider : null;
            var immersionPanel = immersionSlider != null ? immersionSlider.transform.parent as RectTransform : null;
            var canvas = immersionPanel != null ? immersionPanel.parent as RectTransform : null;
            if (canvas == null) return false;

            Rect c = canvas.rect;
            RectTransform p = immersionPanel;
            float left = Mathf.Lerp(c.xMin, c.xMax, p.anchorMin.x) + p.offsetMin.x;
            float right = Mathf.Lerp(c.xMin, c.xMax, p.anchorMax.x) + p.offsetMax.x;
            float topEdge = Mathf.Lerp(c.yMin, c.yMax, p.anchorMax.y) + p.offsetMax.y;
            float bottomEdge = Mathf.Lerp(c.yMin, c.yMax, p.anchorMin.y) + p.offsetMin.y;
            float gap = 6f;

            RectTransform Make(string objectName, float pivotY, float edgeY)
            {
                Transform existing = canvas.Find(objectName);
                if (existing != null) Destroy(existing.gameObject);
                var go = new GameObject(objectName, typeof(RectTransform), typeof(Image),
                    typeof(VerticalLayoutGroup), typeof(ContentSizeFitter));
                var rect = (RectTransform)go.transform;
                rect.SetParent(canvas, false);
                AdaptiveUi.CopyImageStyle(immersionPanel.GetComponent<Image>(), go.GetComponent<Image>());
                var layout = go.GetComponent<VerticalLayoutGroup>();
                layout.padding = new RectOffset(15, 15, 12, 12);
                layout.spacing = 8f;
                layout.childControlWidth = true;
                layout.childControlHeight = true;
                layout.childForceExpandWidth = true;
                layout.childForceExpandHeight = false;
                go.GetComponent<ContentSizeFitter>().verticalFit = ContentSizeFitter.FitMode.PreferredSize;
                rect.anchorMin = rect.anchorMax = new Vector2(0.5f, 0.5f);
                rect.pivot = new Vector2(0.5f, pivotY);
                rect.sizeDelta = new Vector2(right - left, 0f);
                rect.anchoredPosition = new Vector2((left + right) * 0.5f - c.center.x, edgeY - c.center.y);
                return rect;
            }

            top = Make("Patient Opacity Panel", 0f, topEdge + gap);
            bottom = Make("Patient Condition Panel", 1f, bottomEdge - gap);
            return true;
        }

        /// <summary>First "Label | Slider | Value" row directly on the main panel (the offset
        /// sliders), cloned to style the opacity sliders.</summary>
        private static Transform FindSliderRowTemplate(RectTransform mainPanel)
        {
            foreach (Slider slider in mainPanel.GetComponentsInChildren<Slider>(true))
            {
                Transform row = slider.transform.parent;
                if (row != null && row.parent == mainPanel && row.GetComponent<HorizontalLayoutGroup>() != null)
                    return row;
            }
            return null;
        }

        /// <summary>Second column left of the main panel, top-aligned with it and styled
        /// from it. Height follows content.</summary>
        private RectTransform EnsureToolsPanel(RectTransform mainPanel)
        {
            var canvas = mainPanel.parent as RectTransform;
            Transform existing = canvas != null ? canvas.Find(ToolsPanelName) : null;
            if (existing != null) return (RectTransform)existing;

            var panelObject = new GameObject(ToolsPanelName, typeof(RectTransform), typeof(Image),
                typeof(VerticalLayoutGroup));
            var panel = (RectTransform)panelObject.transform;
            panel.SetParent(mainPanel.parent, false);
            AdaptiveUi.CopyImageStyle(mainPanel.GetComponent<Image>(), panelObject.GetComponent<Image>());

            var layout = panelObject.GetComponent<VerticalLayoutGroup>();
            VerticalLayoutGroup mainLayout = mainPanel.GetComponent<VerticalLayoutGroup>();
            if (mainLayout != null)
            {
                layout.padding = new RectOffset(mainLayout.padding.left, mainLayout.padding.right,
                    mainLayout.padding.top, mainLayout.padding.bottom);
                layout.spacing = mainLayout.spacing;
            }
            layout.childControlWidth = true;
            layout.childControlHeight = true;
            layout.childForceExpandWidth = true;
            layout.childForceExpandHeight = false;

            // Match the main panel's header so the column reads as part of the same window.
            Transform mainHeader = mainPanel.Find("Header");
            if (mainHeader != null)
            {
                GameObject header = Instantiate(mainHeader.gameObject, panel);
                header.name = "Header";
                TMP_Text headerText = header.GetComponent<TMP_Text>();
                if (headerText != null) headerText.text = "Calibration Tools";
            }

            // Top-left corner of the main panel in canvas-local space; the column hangs
            // off it to the left so both share a top edge.
            Rect canvasRect = canvas != null ? canvas.rect : new Rect();
            Rect mainRect = mainPanel.rect;
            float mainLeft = mainPanel.localPosition.x - mainPanel.pivot.x * mainRect.width;
            float mainTop = mainPanel.localPosition.y + (1f - mainPanel.pivot.y) * mainRect.height;
            panel.anchorMin = panel.anchorMax = new Vector2(0f, 1f);
            panel.pivot = new Vector2(1f, 1f);
            panel.sizeDelta = new Vector2(mainRect.width, 0f);
            panel.anchoredPosition = new Vector2(
                mainLeft - canvasRect.xMin - toolsPanelGap,
                mainTop - canvasRect.yMax);

            ContentSizeFitter fitter = panelObject.AddComponent<ContentSizeFitter>();
            fitter.verticalFit = ContentSizeFitter.FitMode.PreferredSize;
            return panel;
        }

        private void RefreshLabel()
        {
            _lastLabelRefresh = Time.unscaledTime;
            if (_coverageMonitor != null && forearmDetector != null)
            {
                // Only meaningful while gathering data; hidden otherwise so the column stays short.
                bool hasCoverage = forearmDetector.FullFrameLabeledCount > 0;
                if (_coverageMonitorRoot != null)
                    _coverageMonitorRoot.SetActive(forearmDetector.CaptureEnabled || hasCoverage);
                if (hasCoverage)
                    _coverageMonitor.text = forearmDetector.CaptureCoverageSummary;
            }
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
