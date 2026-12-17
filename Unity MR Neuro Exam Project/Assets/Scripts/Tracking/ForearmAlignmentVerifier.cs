using System.Collections.Generic;
using UnityEngine;
using UnityEngine.UI;
using UnityEngine.InputSystem;
using TMPro;

namespace Tracking
{
    /// <summary>
    /// In-headset check that the auto-labeler's keypoints actually land on the physical arm,
    /// and the gate that stops capture from running before they do.
    ///
    /// Why: real-capture labels are forward-kinematically derived from the manually aligned
    /// forearm pose plus the BLE hinge angle — never from the image. So a misaligned forearm
    /// transform produces labels that are confidently wrong instead of obviously wrong.
    /// The 2026-08 capture set contains frames of a chair carrying three keypoints at
    /// confidence 1.0, and nothing in the pipeline flagged it: trust_flags measures heatmap
    /// peaks and collinearity, not whether the arm is in frame.
    ///
    /// This spawns the exact FK markers produced by the detector's current physical pose.
    /// During vision tracking that pose is the current fused pose; during BLE alignment it
    /// is rebuilt from the aligned forearm transform and BLE hinge angle. Mid is derived
    /// between the final elbow and tip exactly as it is in synthetic training.
    ///
    /// Colours match <see cref="TrackingDebugVisualizer"/>: tip green, mid blue, hinge red.
    /// </summary>
    public class ForearmAlignmentVerifier : MonoBehaviour
    {
        [Header("References")]
        [Tooltip("Detector that owns the FK geometry and alignment gate. Found automatically if empty.")]
        [SerializeField] private ForearmKeypointDetector forearmDetector;

        [Header("Preview Toggle Button")]
        [Tooltip("UI Button that shows/hides the BLE-driven FK keypoint markers.")]
        [SerializeField] private Button previewButton;
        [SerializeField] private TMP_Text previewButtonLabel;

        [Header("Confirm Button")]
        [Tooltip("UI Button that confirms alignment and unlocks auto-labeled capture.")]
        [SerializeField] private Button confirmButton;
        [SerializeField] private TMP_Text confirmButtonLabel;

        [Header("Marker Appearance")]
        [Tooltip("Marker sphere diameter in meters. Small enough to see which part of the arm it lands on.")]
        [SerializeField] private float markerSize = 0.02f;
        [SerializeField] private Color tipColor = new Color(0.2f, 1f, 0.2f, 1f);
        [SerializeField] private Color midColor = new Color(0.2f, 0.5f, 1f, 1f);
        [SerializeField] private Color hingeColor = new Color(1f, 0.25f, 0.2f, 1f);

        [Tooltip("Draw a line along tip↔mid↔hinge. A misaligned arm reads as a floating stick figure.")]
        [SerializeField] private bool drawSkeleton = true;
        [SerializeField] private float skeletonWidth = 0.004f;

        [Header("State")]
        [Tooltip("Show markers from start. Off by default so a normal session renders nothing extra.")]
        [SerializeField] private bool previewOnStart;
        [SerializeField] private float labelRefreshInterval = 0.25f;

        private GameObject _tipMarker, _midMarker, _hingeMarker;
        private LineRenderer _skeleton;
        private Transform _root;
        private KalmanPoseFusion _poseFusion;
        private readonly List<Material> _previewMaterials = new List<Material>();
        private bool _previewActive;
        private float _lastLabelRefresh;

        private const string AlwaysVisibleShaderName = "MRTrainer/AlwaysVisiblePreview";

        [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
        private static void EnsureVerifierExists()
        {
            ForearmKeypointDetector detector = FindFirstObjectByType<ForearmKeypointDetector>();
            if (detector == null || FindFirstObjectByType<ForearmAlignmentVerifier>() != null)
                return;

            ForearmAlignmentVerifier verifier = detector.gameObject.AddComponent<ForearmAlignmentVerifier>();
            verifier.forearmDetector = detector;
            Debug.Log("[AlignmentVerifier] Added FK preview runtime verifier for this scene.");
        }

        // ── Public API ──────────────────────────────────────────

        public bool PreviewActive
        {
            get => _previewActive;
            set
            {
                _previewActive = value;
                if (_root != null) _root.gameObject.SetActive(value);
                RefreshLabels();
            }
        }

        public bool AlignmentConfirmed =>
            forearmDetector != null && forearmDetector.AlignmentConfirmed;

        /// <summary>Runtime wiring entry point used by CaptureToggleUI.</summary>
        public void Configure(
            ForearmKeypointDetector detector,
            Button preview,
            TMP_Text previewLabel,
            Button confirm,
            TMP_Text confirmLabel)
        {
            forearmDetector = detector;
            previewButton = preview;
            previewButtonLabel = previewLabel;
            confirmButton = confirm;
            confirmButtonLabel = confirmLabel;
            RefreshLabels();
        }

        public void TogglePreview()
        {
            PreviewActive = !PreviewActive;
            Debug.Log($"[AlignmentVerifier] FK preview → {PreviewActive}");
        }

        /// <summary>
        /// Confirms the alignment for this session. Deliberately refuses while the preview is
        /// hidden or no fresh BLE-driven FK pose is available — confirming something you have
        /// not looked at is the exact failure this gate exists to prevent.
        /// </summary>
        public void ConfirmAlignment()
        {
            if (forearmDetector == null) return;

            if (forearmDetector.AlignmentConfirmed)
            {
                forearmDetector.AlignmentConfirmed = false;
                Debug.Log("[AlignmentVerifier] Alignment confirmation REVOKED — captures will be saved unlabeled.");
                RefreshLabels();
                return;
            }

            if (!_previewActive)
            {
                Debug.LogWarning("[AlignmentVerifier] Show the FK preview and check the markers against the real arm before confirming.");
                RefreshLabels();
                return;
            }

            // Confirm exactly the pose the preview is drawing. With vision tracking on, that
            // is the fused prior pose (RefreshKinematicPoseFromAlignedForearm deliberately
            // refuses in vision mode), so confirming used to fail there — and Calibrate
            // Vision, which needs both vision tracking and a confirmed alignment, was then
            // only reachable by confirming first in BLE-only mode.
            bool visionOwnsPose = _poseFusion != null && _poseFusion.IsVisionTracking;
            bool poseReady = visionOwnsPose
                ? forearmDetector.TryGetPriorPose(out _, out _, out _)
                    && forearmDetector.TryGetLabelHinge(out _, out _)
                : forearmDetector.RefreshKinematicPoseFromAlignedForearm();
            if (!poseReady)
            {
                Debug.LogWarning(visionOwnsPose
                    ? "[AlignmentVerifier] No valid fused pose with fresh BLE — cannot confirm alignment."
                    : "[AlignmentVerifier] No fresh BLE-driven aligned forearm pose — cannot confirm alignment.");
                RefreshLabels();
                return;
            }

            forearmDetector.AlignmentConfirmed = true;
            Debug.Log("[AlignmentVerifier] Alignment CONFIRMED — auto-labeled capture unlocked.");
            RefreshLabels();
        }

        // ── Lifecycle ───────────────────────────────────────────

        private void Awake()
        {
            if (forearmDetector == null)
                forearmDetector = FindFirstObjectByType<ForearmKeypointDetector>();
            _poseFusion = FindFirstObjectByType<KalmanPoseFusion>();
        }

        private void Start()
        {
            if (previewButton != null) previewButton.onClick.AddListener(TogglePreview);
            if (confirmButton != null) confirmButton.onClick.AddListener(ConfirmAlignment);

            BuildMarkers();
            PreviewActive = previewOnStart;
        }

        private void OnDestroy()
        {
            if (previewButton != null) previewButton.onClick.RemoveListener(TogglePreview);
            if (confirmButton != null) confirmButton.onClick.RemoveListener(ConfirmAlignment);
            if (_root != null) Destroy(_root.gameObject);
            foreach (Material material in _previewMaterials)
                if (material != null) Destroy(material);
            _previewMaterials.Clear();
        }

        /// <summary>
        /// LateUpdate so vision mode uses this frame's fused pose and BLE mode uses the
        /// latest aligned-transform sample. In the Editor, F toggles the preview so the
        /// dataset-generation scene does not need headset-only UI wiring.
        /// </summary>
        private void LateUpdate()
        {
#if UNITY_EDITOR
            var keyboard = Keyboard.current;
            if (keyboard != null && keyboard.fKey.wasPressedThisFrame)
                TogglePreview();
#endif

            if (!_previewActive || forearmDetector == null) return;

            bool visionOwnsPose = _poseFusion != null && _poseFusion.IsVisionTracking;
            bool hasCurrentPose = visionOwnsPose
                ? forearmDetector.TryGetPriorPose(out _, out _, out _)
                : forearmDetector.RefreshKinematicPoseFromAlignedForearm();

            if (!hasCurrentPose
                || !forearmDetector.TryGetPriorPose(out _, out _, out float hingeAngle))
            {
                SetMarkersVisible(false);
                RefreshLabelsThrottled();
                return;
            }

            forearmDetector.GetKeypointsWorld(
                hingeAngle, out Vector3 tip, out Vector3 mid, out Vector3 hingeKp);

            SetMarkersVisible(true);
            _tipMarker.transform.position = tip;
            _midMarker.transform.position = mid;
            _hingeMarker.transform.position = hingeKp;

            if (_skeleton != null)
            {
                _skeleton.SetPosition(0, hingeKp);
                _skeleton.SetPosition(1, mid);
                _skeleton.SetPosition(2, tip);
            }

            RefreshLabelsThrottled();
        }

        // ── Internals ───────────────────────────────────────────

        private void BuildMarkers()
        {
            var rootGo = new GameObject("__ForearmAlignmentPreview__");
            _root = rootGo.transform;

            _tipMarker = CreateMarker("TipMarker", tipColor);
            _midMarker = CreateMarker("MidMarker", midColor);
            _hingeMarker = CreateMarker("HingeMarker", hingeColor);

            if (drawSkeleton)
            {
                var lineGo = new GameObject("Skeleton");
                lineGo.transform.SetParent(_root, false);
                _skeleton = lineGo.AddComponent<LineRenderer>();
                _skeleton.positionCount = 3;
                _skeleton.startWidth = skeletonWidth;
                _skeleton.endWidth = skeletonWidth;
                _skeleton.useWorldSpace = true;
                _skeleton.material = CreateAlwaysVisibleMaterial(Color.white);
                _skeleton.sortingOrder = short.MaxValue;
                _skeleton.startColor = hingeColor;
                _skeleton.endColor = tipColor;
            }
        }

        private GameObject CreateMarker(string markerName, Color color)
        {
            var go = GameObject.CreatePrimitive(PrimitiveType.Sphere);
            go.name = markerName;
            go.transform.SetParent(_root, false);
            go.transform.localScale = Vector3.one * markerSize;

            // Colliders would intercept XR interaction rays aimed at the calibration panels.
            var col = go.GetComponent<Collider>();
            if (col != null) Destroy(col);

            var renderer = go.GetComponent<Renderer>();
            renderer.sharedMaterial = CreateAlwaysVisibleMaterial(color);
            renderer.sortingOrder = short.MaxValue;
            renderer.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.Off;
            renderer.receiveShadows = false;

            return go;
        }

        private Material CreateAlwaysVisibleMaterial(Color color)
        {
            // The verifier is created at runtime, so there is no serialized material
            // reference to protect this shader from build stripping. Loading the
            // Resources asset first guarantees it is present in the headset player.
            Shader shader = Resources.Load<Shader>("AlwaysVisiblePreview");
            if (shader == null)
                shader = Shader.Find(AlwaysVisibleShaderName);
            if (shader == null)
            {
                Debug.LogWarning($"[AlignmentVerifier] Shader '{AlwaysVisibleShaderName}' was not found; " +
                    "FK preview may be occluded by the arm model.");
                shader = Shader.Find("Sprites/Default");
            }

            var material = new Material(shader)
            {
                color = color,
                renderQueue = 5000
            };
            _previewMaterials.Add(material);
            return material;
        }

        private void SetMarkersVisible(bool visible)
        {
            if (_tipMarker != null && _tipMarker.activeSelf != visible)
            {
                _tipMarker.SetActive(visible);
                _midMarker.SetActive(visible);
                _hingeMarker.SetActive(visible);
                if (_skeleton != null) _skeleton.enabled = visible;
            }
        }

        private void RefreshLabelsThrottled()
        {
            if (Time.unscaledTime - _lastLabelRefresh < labelRefreshInterval) return;
            RefreshLabels();
        }

        private void RefreshLabels()
        {
            _lastLabelRefresh = Time.unscaledTime;

            if (previewButtonLabel != null)
            {
                if (!_previewActive)
                {
                    previewButtonLabel.text = "Show FK Preview";
                }
                else if (_poseFusion != null && _poseFusion.IsVisionTracking)
                {
                    previewButtonLabel.text = "Hide FK Preview  (vision FK)";
                }
                else if (forearmDetector != null &&
                         forearmDetector.TryGetLabelHinge(out float angle, out _))
                {
                    previewButtonLabel.text = $"Hide FK Preview  ({angle:F0} deg BLE)";
                }
                else
                {
                    previewButtonLabel.text = "Hide FK Preview  (no BLE)";
                }
            }

            if (confirmButtonLabel != null)
            {
                confirmButtonLabel.text = AlignmentConfirmed
                    ? "Alignment OK (tap to revoke)"
                    : "Confirm Alignment";
            }
        }
    }
}
