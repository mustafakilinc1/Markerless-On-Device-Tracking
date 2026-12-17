using UnityEngine;
using UnityEngine.InputSystem;
using UnityEngine.Rendering;
using UnityEngine.UI;
using TMPro;

namespace Tracking
{
    /// <summary>
    /// Head-locked world-space debug panel for the forearm tracking pipeline.
    ///
    /// Shows, live on the headset:
    ///   - the 192x192 preprocessed crop (the actual CNN input) with tip/mid/hinge
    ///     markers at the detected pixel positions (marker alpha = confidence)
    ///   - the colorized CNN heatmaps (R=hinge, G=tip, B=mid)
    ///   - a status line: confidences, tip/mid angle estimates, fused hinge,
    ///     triangulated pivot state, crop rect, inference time
    ///
    /// A ScreenSpaceOverlay canvas does NOT render in an XR headset — this builds
    /// a world-space canvas at runtime and follows the camera in LateUpdate.
    ///
    /// Toggled by the "Visualization" button on the CalibrationCanvas (wired via
    /// the serialized <see cref="toggleButton"/> reference, same pattern as
    /// KalmanPoseFusion's Tracking button) or the O key in the editor.
    /// </summary>
    [DefaultExecutionOrder(1000)] // after the tracking pipeline
    public class TrackingDebugVisualizer : MonoBehaviour
    {
        [Header("References")]
        [SerializeField] private ForearmKeypointDetector forearmDetector;
        [SerializeField] private HingeAngleEstimator hingeEstimator;
        [SerializeField] private KalmanPoseFusion poseFusion;
        [SerializeField] private VisionBleCalibrator visionBleCalibrator;

        [Header("Toggle Button")]
        [Tooltip("UI Button that toggles the overlay (e.g. the Visualization button on the CalibrationCanvas).")]
        [SerializeField] private Button toggleButton;
        [Tooltip("Label on the toggle button — updated to reflect the current state.")]
        [SerializeField] private TMP_Text toggleButtonLabel;

        [Header("Panel")]
        [Tooltip("Overlay hidden on start; toggled via the button.")]
        [SerializeField] private bool showOverlay;
        [Tooltip("Panel position relative to the head (metres). Slightly above center so the arm below stays visible.")]
        [SerializeField] private Vector3 panelOffset = new Vector3(0f, 0.12f, 0.9f);
        [Tooltip("Position/rotation follow smoothing time constant (seconds). 0 = rigid head-lock.")]
        [SerializeField] private float followSmoothTime = 0.15f;
        [Tooltip("Flip the crop/heatmap display AND marker mapping vertically. Only needed if the crop image appears upside-down relative to reality.")]
        [SerializeField] private bool flipDisplayV;

        // ── Runtime UI ──────────────────────────────────────────
        private Canvas _canvas;
        private RawImage _cropView;
        private RawImage _heatmapView;
        private Text _statusText;
        private RectTransform _tipMarker;
        private RectTransform _midMarker;
        private RectTransform _hingeMarker;
        private Image _tipMarkerImg;
        private Image _midMarkerImg;
        private Image _hingeMarkerImg;
        private Material _overlayMaterial;

        // Overlay queue, after all transparents and after the splat composite (which runs
        // before transparents), so nothing in the scene can draw over the panel.
        private const int OverlayRenderQueue = (int)RenderQueue.Overlay + 100;

        private const float CanvasScale = 0.0005f;           // 1 canvas px = 0.5 mm
        private static readonly Vector2 PanelSize = new Vector2(820f, 430f);
        private const float CropViewSize = 384f;
        private const float HeatmapViewSize = 192f;

        private static readonly Color TipColor   = new Color(0.1f, 1f, 0.1f);   // G channel
        private static readonly Color MidColor   = new Color(0.2f, 0.5f, 1f);   // B channel
        private static readonly Color HingeColor = new Color(1f, 0.2f, 0.2f);   // R channel

        private ForearmDetection _lastDetection;
        private bool _hasDetection;
        private float _lastDetectionTime = float.NegativeInfinity;
        private float _lastTextRefresh;

        private const float StaleAfterSec = 1.5f;
        private bool DetectionIsStale => Time.unscaledTime - _lastDetectionTime > StaleAfterSec;

        // ── Public API ──────────────────────────────────────────

        public bool ShowOverlay
        {
            get => showOverlay;
            set
            {
                showOverlay = value;
                if (_canvas != null) _canvas.gameObject.SetActive(value);
                if (forearmDetector != null) forearmDetector.VisualizeHeatmaps = value;
                if (toggleButtonLabel != null)
                    toggleButtonLabel.text = value ? "Stop Debug Visualization" : "Start Debug Visualization";
            }
        }

        public void ToggleOverlay()
        {
            ShowOverlay = !ShowOverlay;
            Debug.Log($"[TrackingDebug] Overlay toggled → {ShowOverlay}");
        }

        // ── Lifecycle ───────────────────────────────────────────

        private void Awake()
        {
            if (forearmDetector == null)
                forearmDetector = FindFirstObjectByType<ForearmKeypointDetector>();
            if (hingeEstimator == null)
                hingeEstimator = FindFirstObjectByType<HingeAngleEstimator>();
            if (poseFusion == null)
                poseFusion = FindFirstObjectByType<KalmanPoseFusion>();
            if (visionBleCalibrator == null)
                visionBleCalibrator = FindFirstObjectByType<VisionBleCalibrator>();

            BuildPanel();

            if (forearmDetector != null)
                forearmDetector.OnForearmDetected += OnForearmDetected;
        }

        private void Start()
        {
            if (toggleButton != null)
                toggleButton.onClick.AddListener(ToggleOverlay);

            // Apply initial state (canvas active flag, heatmap flag, button label)
            ShowOverlay = showOverlay;
        }

        private void OnDestroy()
        {
            if (forearmDetector != null)
                forearmDetector.OnForearmDetected -= OnForearmDetected;
            if (toggleButton != null)
                toggleButton.onClick.RemoveListener(ToggleOverlay);
            if (_overlayMaterial != null)
                Destroy(_overlayMaterial);
        }

        private void Update()
        {
            var kb = Keyboard.current;
            if (kb != null && kb.oKey.wasPressedThisFrame)
                ToggleOverlay();
        }

        private void LateUpdate()
        {
            if (!showOverlay || _canvas == null) return;

            FollowCamera();

            // Textures can be (re)created after we built the panel — rebind cheaply.
            // A RawImage with a null texture renders opaque WHITE, so keep the views
            // disabled until the first detection produces the debug textures.
            if (forearmDetector != null)
            {
                if (_cropView.texture != forearmDetector.CropDisplayTexture)
                    _cropView.texture = forearmDetector.CropDisplayTexture;
                if (_heatmapView.texture != forearmDetector.HeatmapTexture)
                    _heatmapView.texture = forearmDetector.HeatmapTexture;
                _cropView.enabled = _cropView.texture != null;
                _heatmapView.enabled = _heatmapView.texture != null;
            }

            UpdateMarkers();

            if (Time.unscaledTime - _lastTextRefresh > 0.2f)
            {
                _lastTextRefresh = Time.unscaledTime;
                RefreshStatusText();
            }
        }

        // ── Event handlers ──────────────────────────────────────

        private void OnForearmDetected(ForearmDetection det)
        {
            _lastDetection = det;
            _hasDetection = true;
            _lastDetectionTime = Time.unscaledTime;
        }

        // ── Camera follow ───────────────────────────────────────

        private void FollowCamera()
        {
            var cam = Camera.main;
            if (cam == null) return;

            Transform ct = cam.transform;
            Vector3 targetPos = ct.TransformPoint(panelOffset);
            Quaternion targetRot = ct.rotation;

            Transform t = _canvas.transform;
            if (followSmoothTime <= 0f)
            {
                t.SetPositionAndRotation(targetPos, targetRot);
            }
            else
            {
                float a = 1f - Mathf.Exp(-Time.unscaledDeltaTime / followSmoothTime);
                t.SetPositionAndRotation(
                    Vector3.Lerp(t.position, targetPos, a),
                    Quaternion.Slerp(t.rotation, targetRot, a));
            }
        }

        // ── Marker / text updates ───────────────────────────────

        private void UpdateMarkers()
        {
            // Hide markers when no detection has arrived recently — a frozen last
            // frame with live-looking markers is indistinguishable from working
            // tracking (e.g. camera paused during focus loss).
            if (!_hasDetection || DetectionIsStale)
            {
                _tipMarker.gameObject.SetActive(false);
                _midMarker.gameObject.SetActive(false);
                _hingeMarker.gameObject.SetActive(false);
                return;
            }

            var det = _lastDetection;
            PlaceMarker(_tipMarker, _tipMarkerImg, det.TipPixel, det.TipConfidence, det.CropRect, TipColor);
            PlaceMarker(_midMarker, _midMarkerImg, det.MidPixel, det.MidConfidence, det.CropRect, MidColor);
            PlaceMarker(_hingeMarker, _hingeMarkerImg, det.HingePixel, det.HingeConfidence, det.CropRect, HingeColor);
        }

        private void PlaceMarker(RectTransform marker, Image img, Vector2 fullFramePx,
            float conf, RectInt crop, Color baseColor)
        {
            if (crop.width <= 0 || crop.height <= 0)
            {
                marker.gameObject.SetActive(false);
                return;
            }

            // Full-frame pixels → crop-local 0..1 (v measured from the crop TOP,
            // same convention as the detection coordinates)
            float u = (fullFramePx.x - crop.x) / crop.width;
            float vTop = (fullFramePx.y - crop.y) / crop.height;
            if (flipDisplayV) vTop = 1f - vTop;

            bool onCrop = u >= 0f && u <= 1f && vTop >= 0f && vTop <= 1f;
            marker.gameObject.SetActive(onCrop);
            if (!onCrop) return;

            marker.anchoredPosition = new Vector2(
                (u - 0.5f) * CropViewSize,
                (0.5f - vTop) * CropViewSize);

            // Rejected/gated keypoints (conf 0) show dim so you can still see
            // where the raw peak landed; confident ones are bright.
            Color c = baseColor;
            c.a = Mathf.Lerp(0.25f, 1f, Mathf.Clamp01(conf));
            img.color = c;
        }

        private void RefreshStatusText()
        {
            if (_statusText == null) return;

            var det = _lastDetection;
            if (_hasDetection && DetectionIsStale)
            {
                _statusText.text = $"<color=#ff8800>NO DETECTIONS for " +
                    $"{Time.unscaledTime - _lastDetectionTime:F0}s</color>\n" +
                    "(camera paused / focus lost / detector stopped)";
                return;
            }
            string line1 = _hasDetection
                ? $"tip <color=#22ff22>{det.TipConfidence:F2}</color>  " +
                  $"mid <color=#3388ff>{det.MidConfidence:F2}</color>  " +
                  $"hinge <color=#ff4444>{det.HingeConfidence:F2}</color>  " +
                  $"{det.DetectionTimeMs:F0}ms/{det.DetectionFrames}f  " +
                  $"e2e {det.CaptureToResultMs:F0}ms\n" +
                  (det.ModelAngleValid
                      ? $"NN angle <color=#22ff22>{det.ModelAngleDeg:F1}°</color>  c {det.ModelAngleConfidence:F2}\n"
                      : "NN angle unavailable\n") +
                  $"crop ({det.CropRect.x},{det.CropRect.y} {det.CropRect.width}x{det.CropRect.height})"
                : "waiting for detections...";

            string line2 = "";
            if (hingeEstimator != null)
            {
                if (hingeEstimator.LastUsesDirectModelAngle)
                {
                    line2 = $"\nsource <color=#22ff22>ONNX DIRECT</color>  " +
                            $"est {hingeEstimator.LastFusedAngle:F1} (c {hingeEstimator.LastConfidence:F2})" +
                            $"\ntrust: {FormatTrust(hingeEstimator.LastFrameTrust)}";
                }
                else
                {
                    string pivot = $"pivot {hingeEstimator.LastPivotSource} " +
                        $"z={hingeEstimator.LastPivotDepthM:F2}m " +
                        $"Δanchor={hingeEstimator.LastAnchorPivotDivergenceM:F2}m";
                    if (hingeEstimator.LastRejectReason != HingeAngleEstimator.RejectReason.None)
                        pivot += $" <color=#ffaa22>{hingeEstimator.LastRejectReason}</color>";
                    line2 = $"\ntipA {hingeEstimator.LastAngleTip:F1}  midA {hingeEstimator.LastAngleMid:F1}  " +
                            $"est {hingeEstimator.LastFusedAngle:F1} (c {hingeEstimator.LastConfidence:F2})" +
                            $"\nrms {hingeEstimator.LastReprojRmsPx:F1}px " +
                            $"(t {hingeEstimator.LastTipReprojPx:F0} m {hingeEstimator.LastMidReprojPx:F0}) " +
                            $"kp {hingeEstimator.LastKeypointsUsed}" +
                            (hingeEstimator.LastSolutionAmbiguous ? " <color=#ffaa22>AMBIG</color>" : "") +
                            $"\n{pivot}" +
                            $"\nfit: {FormatTrust(hingeEstimator.LastFrameTrust)}";
                }
            }

            string line3 = poseFusion != null
                ? $"   fused {poseFusion.FusedHingeAngle:F1}"
                : "";

            // Real-capture progress — lets the operator watch the count climb and stop at the goal.
            string line4 = "";
            if (forearmDetector != null && forearmDetector.RealCaptureCount > 0)
            {
                int goal = forearmDetector.CaptureGoal;
                string goalStr = goal > 0 ? $" / {goal}" : "";
                line4 = $"\ncaptures: <color=#22ff22>{forearmDetector.RealLabeledCount}</color>{goalStr} labeled" +
                        $"  ({forearmDetector.RealCaptureCount} saved)";
            }

            string line5 = visionBleCalibrator != null
                ? $"\n{visionBleCalibrator.HudStatus}"
                : "";

            // Session A/B condition (TrackingSessionConditions): the operator cycles it with the
            // left Y button and needs to see which block they are in.
            string label = TrackingSessionConditions.ActiveLabel;
            string line6 = label != "-" && label != TrackingSessionConditions.SceneLabel
                ? $"\ncondition <color=#ffdd22>{label}</color>"
                : "";

            _statusText.text = line1 + line2 + line3 + line4 + line5 + line6;
        }

        /// <summary>Compact per-flag trust readout: green letter = flag set, dim = clear.
        /// C=arc crop, T/M/H=peaks, L=collinear, J=joint tip+mid fit,
        /// Q=unambiguous residual quality, B=inside configured bounds,
        /// V=pivot ray admitted, N=direct neural-network angle.
        ///
        /// J/Q/B are diagnostics only. KalmanPoseFusion gates on continuous confidence
        /// and the EKF innovation test, never on this bit mask.</summary>
        private static string FormatTrust(FrameTrust t)
        {
            var sb = new System.Text.StringBuilder(96);
            void Flag(FrameTrust f, string letter) => sb.Append(
                (t & f) != 0 ? $"<color=#22ff22>{letter}</color>" : $"<color=#555555>{letter}</color>");
            Flag(FrameTrust.ArcCropValid, "C");
            Flag(FrameTrust.PeakTip, "T");
            Flag(FrameTrust.PeakMid, "M");
            Flag(FrameTrust.PeakHinge, "H");
            Flag(FrameTrust.Collinear, "L");
            Flag(FrameTrust.TipMidRatio, "J");
            Flag(FrameTrust.AngleAgreement, "Q");
            Flag(FrameTrust.PhysicalRange, "B");
            Flag(FrameTrust.PivotRayAdmitted, "V");
            Flag(FrameTrust.DirectModelAngle, "N");
            return sb.ToString();
        }

        // ── Panel construction ──────────────────────────────────

        private void BuildPanel()
        {
            var root = new GameObject("TrackingDebugPanel");
            root.transform.SetParent(transform, false);

            _canvas = root.AddComponent<Canvas>();
            _canvas.renderMode = RenderMode.WorldSpace;
            _canvas.sortingOrder = 100;

            var canvasRT = root.GetComponent<RectTransform>();
            canvasRT.sizeDelta = PanelSize;
            root.transform.localScale = Vector3.one * CanvasScale;

            // Background
            var bg = CreateChild(root.transform, "BG", out RectTransform bgRT);
            bgRT.anchorMin = Vector2.zero;
            bgRT.anchorMax = Vector2.one;
            bgRT.offsetMin = Vector2.zero;
            bgRT.offsetMax = Vector2.zero;
            var bgImg = bg.AddComponent<Image>();
            bgImg.color = new Color(0f, 0f, 0f, 0.65f);

            // Crop view (left)
            var crop = CreateChild(root.transform, "CropView", out RectTransform cropRT);
            cropRT.anchorMin = cropRT.anchorMax = new Vector2(0f, 0.5f);
            cropRT.pivot = new Vector2(0f, 0.5f);
            cropRT.anchoredPosition = new Vector2(16f, 0f);
            cropRT.sizeDelta = Vector2.one * CropViewSize;
            _cropView = crop.AddComponent<RawImage>();
            _cropView.color = Color.white;

            _tipMarker   = CreateMarker(cropRT, "TipMarker",   TipColor,   out _tipMarkerImg);
            _midMarker   = CreateMarker(cropRT, "MidMarker",   MidColor,   out _midMarkerImg);
            _hingeMarker = CreateMarker(cropRT, "HingeMarker", HingeColor, out _hingeMarkerImg);

            // Heatmap view (right bottom)
            var hm = CreateChild(root.transform, "HeatmapView", out RectTransform hmRT);
            hmRT.anchorMin = hmRT.anchorMax = new Vector2(1f, 0f);
            hmRT.pivot = new Vector2(1f, 0f);
            hmRT.anchoredPosition = new Vector2(-16f, 16f);
            hmRT.sizeDelta = Vector2.one * HeatmapViewSize;
            _heatmapView = hm.AddComponent<RawImage>();
            _heatmapView.color = Color.white;

            // Status text (right bottom, fills remaining space)
            var txt = CreateChild(root.transform, "StatusText", out RectTransform txtRT);
            txtRT.anchorMin = new Vector2(0f, 0f);
            txtRT.anchorMax = new Vector2(1f, 1f);
            txtRT.offsetMin = new Vector2(CropViewSize + 32f, 12f);
            txtRT.offsetMax = new Vector2(-HeatmapViewSize - 32f, -12f);
            _statusText = txt.AddComponent<Text>();
            _statusText.font = Resources.GetBuiltinResource<Font>("LegacyRuntime.ttf");
            _statusText.fontSize = 26;
            _statusText.color = Color.white;
            _statusText.alignment = TextAnchor.UpperLeft;
            _statusText.horizontalOverflow = HorizontalWrapMode.Overflow;
            _statusText.verticalOverflow = VerticalWrapMode.Overflow;
            _statusText.supportRichText = true;
            _statusText.text = "waiting for detections...";

            // uvRect flip applies only to displayed textures; marker math flips with it
            if (flipDisplayV)
            {
                _cropView.uvRect = new Rect(0f, 1f, 1f, -1f);
                _heatmapView.uvRect = new Rect(0f, 1f, 1f, -1f);
            }

            // Draw on top of everything. The panel floats 0.9 m ahead, which is often behind
            // the virtual patient, and world-space UI depth-tests against the scene by default.
            _overlayMaterial = new Material(Canvas.GetDefaultCanvasMaterial()) { name = "TrackingDebugOverlay" };
            _overlayMaterial.SetInt("unity_GUIZTestMode", (int)CompareFunction.Always);
            _overlayMaterial.renderQueue = OverlayRenderQueue;
            foreach (var graphic in root.GetComponentsInChildren<Graphic>(true))
                graphic.material = _overlayMaterial;

            root.SetActive(false); // ShowOverlay applies the real state in Start
        }

        private static GameObject CreateChild(Transform parent, string name, out RectTransform rt)
        {
            var go = new GameObject(name);
            go.transform.SetParent(parent, false);
            rt = go.AddComponent<RectTransform>();
            return go;
        }

        private static RectTransform CreateMarker(Transform parent, string name, Color color, out Image img)
        {
            var go = new GameObject(name);
            go.transform.SetParent(parent, false);
            var rt = go.AddComponent<RectTransform>();
            rt.anchorMin = rt.anchorMax = new Vector2(0.5f, 0.5f);
            rt.sizeDelta = new Vector2(14f, 14f);
            rt.localRotation = Quaternion.Euler(0f, 0f, 45f); // diamond — distinct from image content
            img = go.AddComponent<Image>();
            img.color = color;
            img.raycastTarget = false;
            go.SetActive(false);
            return rt;
        }
    }
}
