using System;
using UnityEngine;
using Unity.Collections;
using UnityEngine.Rendering;
using GaussianSplatting.Runtime;
#if UNITY_EDITOR
using UnityEditor;
#endif

/// <summary>
/// Camera-relative analytic Gauss-Newton solver for markerless 6-DOF base pose
/// + 1-DOF hinge angle tracking.
///
/// <b>How keypoints work (the core concept):</b>
///
/// You define a set of 3D keypoints in the robot base's local coordinate frame.
/// These are fixed anatomical points on the robot arm — base corners, the elbow
/// pivot, the forearm tip — that are visually distinct and detectable.
///
/// Each frame:
///   1. <b>Detect in 2D</b> — KeypointDetector2D (Sentis CNN or bootstrap edge-snap)
///      finds WHERE these same points appear in the passthrough camera image, giving
///      (u, v) pixel coordinates with confidence scores.
///
///   2. <b>Project 3D→2D</b> — The solver projects its current estimate of the 3D
///      keypoints through the camera pinhole model:  π( T_cam·p_3D ) → (û, v̂).
///      Forearm keypoints are rotated by the hinge angle before projection.
///
///   3. <b>Minimize error</b> — The solver adjusts the robot's world pose (6-DOF)
///      and hinge angle (1-DOF) to minimize Σ‖(û,v̂) − (u,v)‖² — the pixel error
///      between <i>predicted</i> and <i>detected</i> 2D positions.
///
/// Keypoint groups:
///   <b>Base</b>    — Static in the base frame (corners, pivot).  Drive 6-DOF pose.
///   <b>Forearm</b> — Rotate with the hinge angle.  Drive hinge + contribute to pose.
///
/// <b>Where to place keypoints:</b>
///   Choose visually distinct, trackable locations on the robot arm:
///   - High-contrast edges/corners of the base
///   - The elbow pivot (mechanical joint center)
///   - The tip of the forearm / tool center point
///   Avoid featureless flat surfaces — the detector needs texture/edges to lock onto.
///
/// Architecture (per the 3DGS Tracking Redesign plan):
///
///   Predict:  T_co⁻ = T_wc⁻¹ · T_wo(t⁻)     ← head-motion decoupling
///   Solve:    min Σ ρ(‖π(T_co·p_k(θ)) − û_k‖) + λ_p‖q ⊖ q_anchor‖²
///             analytic Jacobians in pixel units, column preconditioning,
///             7×7 Cholesky, Levenberg-Marquardt damping.
///   Correct:  T_co⁺ = exp(ξ̂)·T_co⁻
///   Map back: T_wo = T_wc·T_co⁺
///
/// Emits the same <see cref="OnPoseOptimized"/> event as SplatPoseOptimizer
/// so KalmanPoseFusion can consume it without changes.
///
/// Phase 3 — Camera-relative analytic solver (core of the redesign).
/// </summary>
public class SparsePoseSolver : MonoBehaviour
{
    // ── Events ──────────────────────────────────────────────────

    /// <summary>
    /// Fired after each solve with offsets relative to the prior pose.
    /// Signature matches SplatPoseOptimizer.OnPoseOptimized so KalmanPoseFusion
    /// can consume it unchanged:
    ///   transOffset: world-space position offset from prior (meters)
    ///   rotOffset:   world-space rotation offset from prior (quaternion)
    ///   hingeOffset: hinge angle offset from prior (degrees)
    ///   confidence:  scalar confidence [0,1] from inlier ratio and reprojection RMSE
    /// </summary>
    public event Action<Vector3, Quaternion, float, float> OnPoseOptimized;

    // ── Inspector: Dependencies ─────────────────────────────────

    [Header("Dependencies")]
    [SerializeField] private KeypointDetector2D keypointDetector;
    [SerializeField] private CameraFrameProvider cameraProvider;
    [SerializeField] private OcclusionMaskGenerator occlusionMaskGen;

    // ── Inspector: 3D Keypoint Definitions ──────────────────────

    [Header("3D Keypoints")]
    [Tooltip("Keypoints in the robot base's local space. Base-group keypoints are static; " +
             "forearm-group keypoints are transformed by the hinge angle during the solve. " +
             "Order must match the 2D detector output (keypoint k in this array → Keypoints[k] from detector).")]
    [SerializeField] private DetectorKeypoint3D[] keypoints = new DetectorKeypoint3D[]
    {
        new DetectorKeypoint3D { name = "base_ctl", localPosition = new Vector3(-0.14f, -0.11f, 0f), minConfidence = 0.10f, group = KeypointGroup.Base },
        new DetectorKeypoint3D { name = "base_ctr", localPosition = new Vector3(0.14f, -0.11f, 0f), minConfidence = 0.10f, group = KeypointGroup.Base },
        new DetectorKeypoint3D { name = "base_cbl", localPosition = new Vector3(-0.21f, 0.95f, 0f), minConfidence = 0.10f, group = KeypointGroup.Base },
        new DetectorKeypoint3D { name = "base_cbr", localPosition = new Vector3(0.18f, 0.95f, 0f), minConfidence = 0.10f, group = KeypointGroup.Base },
        new DetectorKeypoint3D { name = "elbow_pivot", localPosition = new Vector3(0.38f, 0f, 0f), minConfidence = 0.10f, group = KeypointGroup.Base },
        new DetectorKeypoint3D { name = "forearm_end", localPosition = new Vector3(0.38f, 0.26f, -1.53f), minConfidence = 0.10f, group = KeypointGroup.Forearm },
    };

    /// <summary>
    /// Public accessor so KeypointDetector2D can use the same keypoint
    /// definitions for 2D detection — ensures 2D-3D correspondence integrity.
    /// </summary>
    public DetectorKeypoint3D[] GetKeypoints() => keypoints;

    public Vector3 HingeLocalPivot => hingeLocalPivot;
    public Vector3 HingeLocalAxis  => hingeLocalAxis;

    // ── Debug accessors (for TrackingDebugVisualizer) ────────────

    /// <summary>Current camera-to-object transform (last solve result, prior if converged=fail).</summary>
    public Matrix4x4 CurrentT_co => _currentT_co;

    /// <summary>Current hinge angle from the last successful solve.</summary>
    public float CurrentHingeAngle => _currentHingeAngle;

    /// <summary>Prior world position fed by KalmanPoseFusion (before solve).</summary>
    public Vector3 CurrentPriorWorldPos => _priorWorldPos;

    /// <summary>Prior world rotation fed by KalmanPoseFusion (before solve).</summary>
    public Quaternion CurrentPriorWorldRot => _priorWorldRot;

    /// <summary>Prior hinge angle fed by KalmanPoseFusion (before solve).</summary>
    public float CurrentPriorHingeAngle => _priorHingeAngle;

    /// <summary>Camera-to-world matrix for the frame of the last detection.</summary>
    public Matrix4x4 LastCameraToWorld => _lastT_wc;

    /// <summary>
    /// World-space scale of the robot base transform.  Multiplied into keypoint
    /// local positions when projecting to world space, so that CAD-measured
    /// keypoints align with the rendered 3DGS model when there is a 5–10％ scale
    /// mismatch between them.
    /// </summary>
    /// <summary>
    /// VISUAL scale of the rendered splat. Use this ONLY for things that must line up with
    /// the rendered model — principally synthetic label generation, which labels pixels in
    /// an image of that render.
    ///
    /// Do NOT use it for physical geometry. The splat root scale (0.20) is chosen so the
    /// rendered arm looks right; it is not a measurement of the real arm. Physical geometry
    /// must come from <see cref="PhysicalKeypointScale"/>, which is derived from a measured
    /// length. Conflating the two is how the arc crop ended up projecting an arm 1.78x too
    /// small, which keeps FrameTrust.ArcCropValid clear and gates the direct model-angle
    /// path shut.
    /// </summary>
    public Vector3 BaseKeypointScale
    {
        get
        {
            // Inspector override takes priority; auto-detect otherwise.
            if (_baseKeypointScaleOverride != Vector3.zero)
                return _baseKeypointScaleOverride;
            RefreshAutoBaseScale();
            return _autoBaseKeypointScale;
        }
    }

    /// <summary>
    /// PHYSICAL scale: what the keypoint local positions must be multiplied by to land on
    /// the real arm, in metres. Derived from <c>physicalForearmLengthM</c> (a tape-measure
    /// number) divided by the local elbow->tip distance — never from the splat's visual
    /// scale.
    ///
    /// Note this is irrelevant to the hinge-ray angle solve, where a uniform scale error is
    /// exactly degenerate with pivot depth. It matters for the metric consumers that have no
    /// free depth: the arc crop, the fixed-pivot solver branch, and FK keypoint previews.
    /// </summary>
    public Vector3 PhysicalKeypointScale
    {
        get
        {
            float localLen = LocalElbowToTipDistance;
            if (physicalForearmLengthM > 1e-4f && localLen > 1e-4f)
            {
                float s = physicalForearmLengthM / localLen;
                return new Vector3(s, s, s);
            }
            // No measurement configured — fall back to the visual scale so behaviour is
            // unchanged rather than silently zero.
            return BaseKeypointScale;
        }
    }

    /// <summary>Local-space elbow_pivot -> forearm_tip distance, before any scaling.</summary>
    public float LocalElbowToTipDistance
    {
        get
        {
            if (_localElbowToTip > 0f) return _localElbowToTip;
            if (keypoints == null) return 0f;
            Vector3 elbow = Vector3.zero, tip = Vector3.zero;
            bool haveE = false, haveT = false;
            for (int i = 0; i < keypoints.Length; i++)
            {
                string n = keypoints[i].name;
                if (n == null) continue;
                if (n.Contains("elbow_pivot")) { elbow = keypoints[i].localPosition; haveE = true; }
                if (n.Contains("forearm_tip") || n.Contains("forearm_end"))
                { tip = keypoints[i].localPosition; haveT = true; }
            }
            if (!haveE || !haveT) return 0f;
            _localElbowToTip = (tip - elbow).magnitude;
            return _localElbowToTip;
        }
    }

    /// <summary>
    /// Re-reads the base transform scale, memoised per frame. This used to be captured
    /// once in Awake(), which runs before SplatArmOffsetController.Start() applies its
    /// PlayerPrefs scaleOffset to that same transform — so any saved scale calibration
    /// left the cached value stale by exactly (1 + scaleOffset) for the whole session.
    /// Whether the display scale offset is included is <see cref="keypointScaleFollowsDisplayScale"/>:
    /// included when the rendered splat is the geometry (the scale slider sizes a new
    /// reconstruction to the real arm), excluded when the slider is display-only.
    /// </summary>
    private void RefreshAutoBaseScale()
    {
        if (_baseScaleResolved && _baseScaleFrame == Time.frameCount) return;
        _baseScaleFrame = Time.frameCount;

        if (_baseScaleTransform == null)
        {
            var opt = FindFirstObjectByType<SplatPoseOptimizer>();
            _baseScaleTransform = opt != null ? opt.baseTransform : null;
        }
        if (_baseScaleTransform == null) return;

        Vector3 resolved = _baseScaleTransform.lossyScale;
        var offsets = _baseScaleTransform.GetComponent<SplatArmOffsetController>();
        if (offsets != null && offsets.HasCleanFrame && !keypointScaleFollowsDisplayScale)
        {
            // Undo only this link's display scale offset; ancestors stay as-is.
            Vector3 live = _baseScaleTransform.localScale;
            Vector3 clean = offsets.CleanLocalScale;
            resolved = new Vector3(
                live.x != 0f ? resolved.x * clean.x / live.x : resolved.x,
                live.y != 0f ? resolved.y * clean.y / live.y : resolved.y,
                live.z != 0f ? resolved.z * clean.z / live.z : resolved.z);
        }

        bool changed = !_baseScaleResolved
            || (resolved - _autoBaseKeypointScale).sqrMagnitude > 1e-10f;
        if (changed)
        {
            string prev = _baseScaleResolved ? _autoBaseKeypointScale.ToString("F3") : "<unresolved>";
            string note = offsets == null ? ""
            : keypointScaleFollowsDisplayScale ? ", display scale offset INCLUDED"
            : ", display scale offset excluded";
            Debug.Log($"[SparsePoseSolver] BaseKeypointScale {prev} -> {resolved.ToString("F3")} " +
                $"(from {_baseScaleTransform.name}.lossyScale{note})");
        }
        _autoBaseKeypointScale = resolved;
        _baseScaleResolved = true;
    }

    /// <summary>One-shot report separating the VISUAL splat scale from the PHYSICAL geometry
    /// scale, so a future session never has to re-derive which is which.</summary>
    private void LogScaleContract()
    {
        float localLen = LocalElbowToTipDistance;
        Vector3 vis = BaseKeypointScale;
        Vector3 phys = PhysicalKeypointScale;
        Debug.Log($"[SparsePoseSolver] scale contract | " +
            $"VISUAL (render/labels only)={vis.ToString("F3")} " +
            $"-> renders elbow-tip at {(localLen * vis.x):F3} m | " +
            $"PHYSICAL (all geometry)={phys.ToString("F3")} " +
            $"-> {(localLen * phys.x):F3} m from measured " +
            $"physicalForearmLengthM={physicalForearmLengthM:F3} m " +
            $"(localElbowToTip={localLen:F4} units)");
    }

    /// <summary>
    /// Re-derives elbow_pivot and forearm_tip from the scene hierarchy (SplatPoseOptimizer +
    /// Gaussian splat bounds).  Call after moving transforms or on startup.
    /// </summary>
    [ContextMenu("Sync Keypoints From Scene")]
    public void SyncKeypointsFromHierarchy()
    {
        var optimiser = FindFirstObjectByType<SplatPoseOptimizer>();
        if (optimiser == null || optimiser.baseTransform == null)
        {
            Debug.LogWarning("[SparsePoseSolver] SyncKeypointsFromHierarchy: no SplatPoseOptimizer.");
            return;
        }

        Transform baseT = optimiser.baseTransform;

        if (optimiser.hingeTransform != null)
        {
            hingeLocalPivot = KeypointGeometry.HingePivotBaseLocal(baseT, optimiser.hingeTransform);
            hingeLocalAxis  = baseT.InverseTransformDirection(optimiser.hingeTransform.right).normalized;
        }

        if (keypoints == null || keypoints.Length == 0)
            keypoints = GetHardcodedDefaultKeypoints();

        // Cache base corner positions from the scene AABB
        bool haveBaseCorners = false;
        Vector3 baseCenter = Vector3.zero;
        Vector3 baseExt = Vector3.zero;
        var baseRenderer = baseT.GetComponentInChildren<GaussianSplatRenderer>();
        if (baseRenderer != null && baseRenderer.asset != null)
        {
            var asset = baseRenderer.asset;
            Bounds b = new Bounds((asset.boundsMin + asset.boundsMax) * 0.5f, asset.boundsMax - asset.boundsMin);
            baseCenter = KeypointGeometry.AssetPointToBaseLocal(b.center, baseRenderer, baseT);
            Vector3 worldExt = baseRenderer.transform.TransformVector(b.extents);
            baseExt = baseT.InverseTransformVector(worldExt);
            baseExt = new Vector3(Mathf.Abs(baseExt.x), Mathf.Abs(baseExt.y), Mathf.Abs(baseExt.z));
            haveBaseCorners = true;
        }

        for (int i = 0; i < keypoints.Length; i++)
        {
            if (keypoints[i].name == "elbow_pivot" && optimiser.hingeTransform != null)
            {
                var old = keypoints[i].localPosition;
                keypoints[i].localPosition = hingeLocalPivot;
                Debug.Log($"[SparsePoseSolver] Synced elbow_pivot: {old} → {hingeLocalPivot}");
            }

            if (keypoints[i].group == KeypointGroup.Forearm && optimiser.forearmTransform != null)
            {
                var forearmRenderer = optimiser.forearmTransform.GetComponentInChildren<GaussianSplatRenderer>();
                if (forearmRenderer != null &&
                    KeypointGeometry.TryGetForearmTipBaseLocal(baseT, optimiser.hingeTransform, forearmRenderer, out Vector3 tip))
                {
                    Vector3 elbowLocal = optimiser.hingeTransform != null
                        ? KeypointGeometry.HingePivotBaseLocal(baseT, optimiser.hingeTransform)
                        : hingeLocalPivot;
                    Vector3 forearmDir = (tip - elbowLocal).normalized;
                    float forearmLen = Vector3.Distance(tip, elbowLocal);

                    var old = keypoints[i].localPosition;
                    if (keypoints[i].name == "forearm_end" || keypoints[i].name == "forearm_tip")
                    {
                        keypoints[i].localPosition = tip;
                    }
                    else if (keypoints[i].name == "forearm_mid")
                    {
                        keypoints[i].localPosition = elbowLocal + forearmDir * forearmLen * 0.5f;
                    }
                    else if (keypoints[i].name == "forearm_root")
                    {
                        keypoints[i].localPosition = elbowLocal + forearmDir * forearmLen * 0.15f;
                    }
                    else
                    {
                        keypoints[i].localPosition = tip; // fallback for any renamed forearm keypoint
                    }
                    Debug.Log($"[SparsePoseSolver] Synced {keypoints[i].name}: {old} → {keypoints[i].localPosition}");
                }
            }

            // Regenerate base corner keypoints from the latest scene AABB
            if (haveBaseCorners && keypoints[i].name.StartsWith("base_c"))
            {
                var old = keypoints[i].localPosition;
                Vector3 corner = baseCenter;
                switch (keypoints[i].name)
                {
                    case "base_ctl": corner += new Vector3(-baseExt.x, -baseExt.y, 0); break;
                    case "base_ctr": corner += new Vector3( baseExt.x, -baseExt.y, 0); break;
                    case "base_cbl": corner += new Vector3(-baseExt.x,  baseExt.y, 0); break;
                    case "base_cbr": corner += new Vector3( baseExt.x,  baseExt.y, 0); break;
                }
                keypoints[i].localPosition = corner;
                Debug.Log($"[SparsePoseSolver] Synced {keypoints[i].name}: {old} → {corner}");
            }
        }
    }

    [Header("Gizmo Visualization")]
    [Tooltip("Transform of the robot base GameObject (same as SplatPoseOptimizer.baseTransform). " +
             "Used only at edit time to draw keypoint gizmos in world space.  Auto-found from SplatPoseOptimizer if left null.")]
    [SerializeField] private Transform gizmoBaseTransform;
    [Tooltip("Transform of the forearm/hinge GameObject (same as SplatPoseOptimizer.hingeTransform). " +
             "Used to draw the hinge axis and forearm keypoint arcs.")]
    [SerializeField] private Transform gizmoHingeTransform;

    // ── Inspector: Hinge Geometry ───────────────────────────────

    [Header("Hinge Geometry (Base-Local)")]
    [Tooltip("Position of the elbow hinge pivot in the base's local coordinate frame.")]
    [SerializeField] private Vector3 hingeLocalPivot = Vector3.zero;
    [Tooltip("Unit rotation axis of the hinge in the base's local coordinate frame.")]
    [SerializeField] private Vector3 hingeLocalAxis = Vector3.right;
    [Tooltip("Minimum hinge angle (degrees).")]
    [SerializeField] private float hingeMinAngle = -70f;
    [Tooltip("Maximum hinge angle (degrees).")]
    [SerializeField] private float hingeMaxAngle = 90f;

    [Header("Scale Correction")]
    [Tooltip("VISUAL-scale override for keypoint local positions, used only where they must " +
             "line up with the RENDERED splat (synthetic label generation). " +
             "Set to (0,0,0) to auto-detect from baseTransform.lossyScale. " +
             "This is NOT the physical arm size — see physicalForearmLengthM.")]
    [SerializeField] private Vector3 _baseKeypointScaleOverride = Vector3.zero;
    private Vector3 _autoBaseKeypointScale = Vector3.one;

    [Tooltip("MEASURED physical forearm length in metres, elbow_pivot to forearm_tip on the " +
             "REAL arm. A tape-measure number, deliberately independent of the splat root " +
             "scale, which is a VISUAL choice and must not be used for geometry. " +
             "Set 0 to fall back to the visual scale.")]
    [SerializeField] private float physicalForearmLengthM = 0.46f;

    [Tooltip("Include the operator's UI scale offset (SplatArmOffsetController.scaleOffset) in " +
             "the auto-detected keypoint scale. On when the rendered splat IS the geometry: the " +
             "scale slider is then how a new reconstruction is sized to the real arm, and the FK " +
             "preview, capture labels and arc crop must follow it. Off restores the old contract " +
             "(the slider is display-only and keypoints keep the authored scale).")]
    [SerializeField] private bool keypointScaleFollowsDisplayScale = true;
    private float _localElbowToTip;
    // Resolved lazily by RefreshAutoBaseScale() and memoised per frame. _baseScaleResolved
    // distinguishes "auto-detect returned 1.0" from "auto-detect never ran" — previously
    // both presented as the Vector3.one field initialiser.
    private Transform _baseScaleTransform;
    private bool _baseScaleResolved;
    private int _baseScaleFrame = -1;

    // ── Inspector: Solver Settings ──────────────────────────────

    [Header("Gauss-Newton Settings")]
    [Tooltip("Maximum Gauss-Newton iterations per frame.")]
    [Range(2, 15)] [SerializeField] private int maxIterations = 4;
    [Tooltip("Convergence threshold on the norm of the update vector (trans=m, rot=rad, hinge=deg).")]
    [Range(0.0001f, 0.1f)] [SerializeField] private float convergenceThreshold = 0.001f;
    [Tooltip("Minimum number of inlier keypoints (conf > 0.3) required to perform a base update.")]
    [Range(2, 10)] [SerializeField] private int minBaseInliers = 2;
    [Tooltip("Minimum number of forearm inliers required to update hinge from keypoints alone.")]
    [Range(1, 5)] [SerializeField] private int minForearmInliers = 1;

    [Header("Levenberg-Marquardt Damping")]
    [Tooltip("Initial LM damping factor. Auto-scaled at first solve to τ·max(diag(H)) if < 10.")]
    [Range(0.01f, 10f)] [SerializeField] private float initialLambda = 0.5f;
    [Tooltip("Factor to divide λ when step decreases loss (gain ratio > 0.75).")]
    [Range(1.1f, 10f)] [SerializeField] private float lambdaDownFactor = 2.0f;
    [Tooltip("Factor to multiply λ when step increases loss (gain ratio < 0.25). " +
             "Reduced 2.0→1.3 to slow escalation with noisy bootstrap keypoints.")]
    [Range(1.1f, 10f)] [SerializeField] private float lambdaUpFactor = 1.3f;
    [Tooltip("Minimum λ (prevents singular Hessian).")]
    [Range(1e-6f, 1f)] [SerializeField] private float minLambda = 1e-4f;
    [Tooltip("Maximum λ cap — prevents unbounded growth from persistent step rejection.  " +
             "Lowered to ~1.5× the typical auto-scaled λ (~35K) so stuck solves fail fast.")]
    [SerializeField] private float maxLambda = 50000f;
    [Tooltip("Number of consecutive failed solves before auto-resetting λ to initialLambda. " +
             "Increased 10→25: fewer resets prevent λ-churn with noisy keypoints.")]
    [SerializeField] private int lambdaResetFailCount = 25;
    [Tooltip("Extra damping multiplier for the depth (Z) translation DOF to compensate for depth ambiguity.")]
    [Range(1f, 100f)] [SerializeField] private float depthDampingMultiplier = 10f;

    [Header("Anchor Prior")]
    [Tooltip("Soft prior weight pulling the estimate toward the anchor/EKF prior. " +
             "Equivalent to adding λ_p·I to the Hessian.  Higher = stronger clamping.")]
    [Range(0f, 100f)] [SerializeField] private float anchorPriorWeight = 5f;

    [Header("Contour SDF Term (Phase 4)")]
    [Tooltip("Weight λ_c for the sparse contour SDF term.  Each contour sample adds " +
             "λ_c · SDF(π(c_m))² to the loss, pushing projected silhouette samples " +
             "toward detected edges in the JFA distance field.  0 = disabled.")]
    [Range(0f, 10f)] [SerializeField] private float contourSDFWeight = 0.3f;
    [Tooltip("3D points on the robot arm silhouette (base or forearm local space). " +
             "Projected and sampled against the JFA SDF each frame.\n\n" +
             "Suggestion: 64-128 evenly-spaced points around the arm's visible boundary.")]
    [SerializeField] private ContourSample3D[] contourSamples = new ContourSample3D[0];

    [Header("GPU Acceleration (Phase 6)")]
    [Tooltip("Compute shader for GPU-accelerated normal equations.  Uses groupshared " +
             "float reduction, no atomics, one tiny async readback per frame.")]
    [SerializeField] private ComputeShader sparseContourComputeShader;
    [Tooltip("When enabled and shader is assigned, keypoint + contour Jacobian " +
             "accumulation runs on GPU. Falls back to CPU if shader is null, and " +
             "is not used when contourSDFWeight = 0.")]
    [SerializeField] private bool useGpuNormalEquations = false;

    [Header("Huber Loss")]

    [Header("Huber Loss")]
    [Tooltip("Huber loss threshold in pixels.  Residuals beyond this are linearly weighted.")]
    [Range(1f, 50f)] [SerializeField] private float huberDeltaPx = 5f;

    [Header("Rate Limiting (per-frame max delta)")]
    [Tooltip("Maximum position change per frame (meters).")]
    [SerializeField] private float maxTransPerFrame = 0.015f;
    [Tooltip("Maximum rotation change per frame (degrees).")]
    [SerializeField] private float maxRotDegPerFrame = 5f;
    [Tooltip("Maximum hinge change per frame (degrees).")]
    [SerializeField] private float maxHingeDegPerFrame = 10f;

    [Header("Temporal Smoothing (EMA)")]
    [Tooltip("EMA time constant for translation offsets (seconds).  0 = no smoothing.")]
    [Range(0f, 0.5f)] [SerializeField] private float translationSmoothTau = 0.06f;
    [Tooltip("EMA time constant for rotation offsets (seconds).")]
    [Range(0f, 0.5f)] [SerializeField] private float rotationSmoothTau = 0.06f;
    [Tooltip("EMA time constant for hinge offset (seconds).")]
    [Range(0f, 0.5f)] [SerializeField] private float hingeSmoothTau = 0.04f;

    [Header("Diagnostics (Read-Only)")]
    [SerializeField] private int    iterationCount;
    [SerializeField] private float  finalRMSEReprojPx;
    [SerializeField] private float  effectiveConfidence;
    [SerializeField] private int    baseInlierCount;
    [SerializeField] private int    forearmInlierCount;
    [SerializeField] private float  currentLambda;
    [SerializeField] private Vector3 debugTransDelta;
    [SerializeField] private Vector3 debugRotDelta;
    [SerializeField] private float  debugHingeDelta;
    [SerializeField] private int    contourSampleCount;
    [SerializeField] private float  contourRMSESDF;
    [Tooltip("Select backend: SparseAnalytic or DenseGPU.  DenseGPU delegates to SplatPoseOptimizer.")]
    [SerializeField] private TrackingBackend backend = TrackingBackend.SparseAnalytic;

    // ── Prior State ─────────────────────────────────────────────

    private Vector3    _priorWorldPos;
    private Quaternion _priorWorldRot;
    private float      _priorHingeAngle;
    private bool       _priorsValid;

    // ── Smoothed Offsets (output) ───────────────────────────────

    private Vector3 _smoothTransOffset = Vector3.zero;
    private Vector3 _smoothRotOffset   = Vector3.zero;
    private float   _smoothHingeOffset;

    // ── Previous-Frame Offsets (rate limiting) ──────────────────

    private Vector3 _prevTransOffset;
    private Vector3 _prevRotOffset;
    private float   _prevHingeOffset;

    // ── LM State ────────────────────────────────────────────────

    private float _lambda;
    private int   _consecutiveFailCount; // auto-reset λ after N consecutive fails

    // ── Cached Camera Pose ──────────────────────────────────────

    private Matrix4x4 _lastT_wc = Matrix4x4.identity;

    // ── Last Solve Result (for debug viz) ────────────────────────

    private Matrix4x4 _currentT_co = Matrix4x4.identity;
    private float     _currentHingeAngle;

    // ── Logging ─────────────────────────────────────────────────

    private int  _solveCount;
    private int  _failCount;
    private bool _warnedNoKeypoints;
    private bool _warnedReducedSolve;
    private bool _warnedSolverDiag;
    private bool _warnedInlierDiag;
    private bool _warnedLMInnerDiag; // log once per run: first LM inner iteration detail
    private bool _warnedSdfSaturated; // log once per run: contour SDF saturated

    // ── GPU Buffers ──────────────────────────────────────────────

    private ComputeBuffer _gpuKeypoints3D;
    private ComputeBuffer _gpuKeypointGroups;
    private ComputeBuffer _gpuDetections2D;
    private ComputeBuffer _gpuConfidences;
    private ComputeBuffer _gpuContourSamples3D;
    private ComputeBuffer _gpuContourGroups;
    private ComputeBuffer _gpuOutput;
    private int          _gpuKernelIndex;
    private bool         _gpuBuffersReady;
    private float[]      _gpuReadbackFloats = new float[40]; // reusable readback array

    // ── Lifecycle ───────────────────────────────────────────────

    private void Awake()
    {
        _lambda = initialLambda;

        if (keypoints == null || keypoints.Length == 0)
            keypoints = GetHardcodedDefaultKeypoints();

        // Clamp minConfidence: scene-serialized values may be too high (0.30)
        // from old auto-generation, rejecting valid bootstrap detections at 0.18-0.28.
        for (int i = 0; i < keypoints.Length; i++)
        {
            float clamped = Mathf.Min(keypoints[i].minConfidence, 0.15f);
            if (keypoints[i].minConfidence != clamped)
            {
                Debug.Log($"[SparsePoseSolver] Clamping {keypoints[i].name}.minConfidence {keypoints[i].minConfidence}→{clamped}");
                keypoints[i].minConfidence = clamped;
            }
        }

        // Base scale is resolved lazily in RefreshAutoBaseScale() rather than captured
        // here: Awake() runs before SplatArmOffsetController.Start() rescales the same
        // transform, so an Awake-time snapshot goes stale for the whole session.
        var opt = FindFirstObjectByType<SplatPoseOptimizer>();
        if (opt != null) _baseScaleTransform = opt.baseTransform;

        // WI-8: IL2CPP serialized-default safety — field default is 50K,
        // but a build that deserializes 0 would lock the solver.
        if (maxLambda < 100f)
            maxLambda = 50000f;
        if (lambdaUpFactor < 1.001f)
            lambdaUpFactor = 1.3f;
        if (lambdaDownFactor < 1.01f)
            lambdaDownFactor = 2.0f;
        if (minLambda < 1e-7f)
            minLambda = 1e-4f;
        // anchorPriorWeight = 0 is valid (disables the prior), but NaN is not.
        if (float.IsNaN(anchorPriorWeight))
            anchorPriorWeight = 5f;

        // Always derive hinge pivot from the elbow_pivot keypoint.
        // The hinge pivot IS the elbow — they cannot differ.
        for (int i = 0; i < keypoints.Length; i++)
        {
            if (keypoints[i].name == "elbow_pivot")
            {
                var oldPivot = hingeLocalPivot;
                hingeLocalPivot = keypoints[i].localPosition;
                if (oldPivot != hingeLocalPivot)
                    Debug.Log($"[SparsePoseSolver] Overriding stale hinge pivot {oldPivot} with elbow_pivot keypoint: {hingeLocalPivot}");
                else
                    Debug.Log($"[SparsePoseSolver] hingeLocalPivot = elbow_pivot = {hingeLocalPivot}");
                break;
            }
        }

        // Scene-sync is manual-only (right-click → "Sync Keypoints From Scene").
        // Auto-sync would overwrite CAD-measured inspector keypoints with
        // splat-bounds-derived positions that put the forearm tip behind the camera.
        // Use the context menu explicitly after moving transforms or splats.
    }

    private void Start()
    {
        if (cameraProvider == null)
            cameraProvider = FindFirstObjectByType<CameraFrameProvider>();

        if (keypointDetector == null)
            keypointDetector = FindFirstObjectByType<KeypointDetector2D>();

        if (occlusionMaskGen == null)
            occlusionMaskGen = FindFirstObjectByType<OcclusionMaskGenerator>();

        if (keypointDetector != null)
            keypointDetector.OnKeypointsDetected += OnKeypointsDetected;

        // Auto-generate contour samples when none configured
        if (contourSamples == null || contourSamples.Length == 0)
            AutoGenerateContourSamplesHelper();

        Debug.Log($"[SparsePoseSolver] Ready — {keypoints?.Length ?? 0} keypoints, " +
            $"{contourSamples?.Length ?? 0} contour samples, " +
            $"backend={backend}, maxIter={maxIterations}" +
            (sparseContourComputeShader != null
                ? $", GPU NE={useGpuNormalEquations}" : ", GPU NE=noShader"));
        LogScaleContract();

        if (sparseContourComputeShader != null)
        {
            _gpuKernelIndex = sparseContourComputeShader.FindKernel("BuildNormalEquations");
            EnsureGpuBuffers();
        }
    }

    private void OnDestroy()
    {
        if (keypointDetector != null)
            keypointDetector.OnKeypointsDetected -= OnKeypointsDetected;
        ReleaseGpuBuffers();
    }

    // ── Public API (mirrors SplatPoseOptimizer) ─────────────────

    /// <summary>
    /// Feed the EKF-predicted pose for the upcoming frame.
    /// Called by KalmanPoseFusion in LateUpdate.
    /// </summary>
    public void SetPriors(Vector3 worldPos, Quaternion worldRot, float hingeAngle)
    {
        _priorWorldPos   = worldPos;
        _priorWorldRot   = worldRot;
        _priorHingeAngle = Mathf.Clamp(hingeAngle, hingeMinAngle, hingeMaxAngle);
        _priorsValid     = true;
    }

    // ── Limb retargeting (arm <-> leg) ──────────────────────────

    /// <summary>Copies this solver's serialized geometry into <paramref name="rig"/> (arm profile capture).</summary>
    public void CaptureRigGeometry(LimbRig rig)
    {
        if (rig == null) return;
        rig.keypoints = keypoints != null ? (DetectorKeypoint3D[])keypoints.Clone() : System.Array.Empty<DetectorKeypoint3D>();
        rig.hingeLocalPivot = hingeLocalPivot;
        rig.hingeLocalAxis = hingeLocalAxis;
        rig.hingeMinAngle = hingeMinAngle;
        rig.hingeMaxAngle = hingeMaxAngle;
        rig.physicalDistalLengthM = physicalForearmLengthM;
    }

    /// <summary>
    /// Points the solver at another rig: keypoints, hinge pivot/axis/limits and physical length come
    /// from the rig profile (authoritative, never re-derived from splat bounds), the base-scale source
    /// switches to the rig's base transform, and all tracking state is reset.
    /// </summary>
    public void ApplyRigGeometry(LimbRig rig)
    {
        if (rig == null) return;
        if (rig.keypoints != null && rig.keypoints.Length > 0)
            keypoints = (DetectorKeypoint3D[])rig.keypoints.Clone();
        hingeLocalPivot = rig.hingeLocalPivot;
        hingeLocalAxis = rig.hingeLocalAxis.sqrMagnitude > 1e-8f ? rig.hingeLocalAxis.normalized : Vector3.right;
        for (int i = 0; i < keypoints.Length; i++)
            if (keypoints[i].name == "elbow_pivot") { hingeLocalPivot = keypoints[i].localPosition; break; }
        hingeMinAngle = rig.hingeMinAngle;
        hingeMaxAngle = rig.hingeMaxAngle;
        physicalForearmLengthM = rig.physicalDistalLengthM;
        gizmoBaseTransform = rig.Base;
        gizmoHingeTransform = rig.hingeTransform;

        _baseScaleTransform = rig.Base;
        _baseScaleResolved = false;
        _baseScaleFrame = -1;
        _localElbowToTip = 0f;
        _priorsValid = false;
        ResetOffsets();
        LogScaleContract();
        Debug.Log($"[SparsePoseSolver] Retargeted to {rig.limb}: {keypoints.Length} keypoints, pivot={hingeLocalPivot}, " +
                  $"axis={hingeLocalAxis}, hinge=[{hingeMinAngle:F1},{hingeMaxAngle:F1}], len={physicalForearmLengthM:F3} m");
    }

    private void OnEnable() { LimbRigManager.LimbChanged += OnLimbChanged; }
    private void OnDisable() { LimbRigManager.LimbChanged -= OnLimbChanged; }

    private LimbRig _appliedRig;

    private void OnLimbChanged(Limb limb) => RetargetTo(LimbRigManager.ActiveRigOrNull);

    /// <summary>
    /// Idempotent per rig: optimiser first, then solver geometry. Other subscribers (the detector)
    /// call this before reading solver geometry so event order does not matter. The first call
    /// (arm at startup) is skipped because the scene is already authored for the arm.
    /// </summary>
    public void RetargetTo(LimbRig rig)
    {
        if (rig == null || rig == _appliedRig) return;
        bool first = _appliedRig == null;
        _appliedRig = rig;
        if (first && rig.limb == Limb.Arm) return;
        var opt = FindFirstObjectByType<SplatPoseOptimizer>();
        if (opt != null) opt.Retarget(rig);
        ApplyRigGeometry(rig);
    }

    public void ResetOffsets()
    {
        _smoothTransOffset = Vector3.zero;
        _smoothRotOffset   = Vector3.zero;
        _smoothHingeOffset = 0f;
        _prevTransOffset   = Vector3.zero;
        _prevRotOffset     = Vector3.zero;
        _prevHingeOffset   = 0f;
        _lambda            = initialLambda;
        _consecutiveFailCount = 0;
    }

    // ── Detection Handler ───────────────────────────────────────

    private void OnKeypointsDetected(KeypointDetectionResult detection)
    {
        if (!_priorsValid) return;
        if (keypoints == null || keypoints.Length == 0)
        {
            if (!_warnedNoKeypoints)
            {
                Debug.LogWarning("[SparsePoseSolver] No 3D keypoints configured. Cannot solve.");
                _warnedNoKeypoints = true;
            }
            return;
        }
        if (detection.Keypoints == null || detection.Keypoints.Length == 0) return;

        float t0 = Time.realtimeSinceStartup;

        // ── Predict: head-motion decoupling ─────────────────────
        // T_co⁻ = T_wc⁻¹ · T_wo⁻   (prior in camera frame)
        Matrix4x4 T_wc = detection.CameraToWorld; // populated by CameraFrameProvider
        _lastT_wc = T_wc;
        Matrix4x4 T_cw = T_wc.inverse;
        Matrix4x4 T_co_pred = T_cw * Matrix4x4.TRS(_priorWorldPos, _priorWorldRot, Vector3.one);

        // ── Solve ───────────────────────────────────────────────
        Matrix4x4 T_co_opt = T_co_pred;
        float hingeOpt = _priorHingeAngle;

        bool converged = SolveGaussNewton(
            detection, T_co_pred, _priorHingeAngle,
            ref T_co_opt, ref hingeOpt);

        // Always capture the best estimate for debug visualization
        _currentT_co = T_co_opt;
        _currentHingeAngle = hingeOpt;

        if (!converged)
        {
            _failCount++;

            // Count valid keypoints for confidence fallback
            int validKps = 0;
            if (detection.Keypoints != null)
            {
                for (int i = 0; i < Mathf.Min(detection.Keypoints.Length, keypoints.Length); i++)
                    if (detection.Confidences[i] >= keypoints[i].minConfidence) validKps++;
            }

            if (_failCount <= 2 || _failCount % 60 == 0)
            {
                Debug.LogWarning($"[SparsePoseSolver] fail #{_failCount} — no convergence. " +
                    $"validKps={validKps}/{keypoints.Length} lambda={_lambda:F2}");
            }

            // WI-3(4) + WI-4a: flat-landscape accept / garbage guard
            // When we have enough inliers but no convergence, the loss landscape is flat
            // (bootstrap tracking the prior).  Emit prior with moderate confidence instead
            // of 0 so the EKF doesn't stall and blow up hinge covariance.
            if (validKps >= minBaseInliers)
            {
                // Emit prior with decayed confidence proportional to inlier ratio.
                // Use 0.6 (was 0.5) to keep the EKF from dropping into visLock=False cycles.
                float decayedConf = Mathf.Clamp01((float)validKps / keypoints.Length * 0.6f);
                OnPoseOptimized?.Invoke(Vector3.zero, Quaternion.identity, 0f, decayedConf);
            }
            else
            {
                // WI-4a: not enough valid keypoints — hold prior with zero confidence
                OnPoseOptimized?.Invoke(Vector3.zero, Quaternion.identity, 0f, 0f);
            }
            return;
        }

        // ── Map back to world frame ─────────────────────────────
        // T_wo = T_wc · T_co⁺
        Matrix4x4 T_wo_opt = T_wc * T_co_opt;
        Vector3    optWorldPos = T_wo_opt.GetPosition();
        Quaternion optWorldRot = T_wo_opt.rotation;

        // ── Compute offsets relative to prior ───────────────────
        Vector3    rawTransOffset = optWorldPos - _priorWorldPos;
        Quaternion rawRotOffsetQ  = optWorldRot * Quaternion.Inverse(_priorWorldRot);
        Vector3    rawRotEuler    = rawRotOffsetQ.eulerAngles;
        rawRotEuler = new Vector3(
            Mathf.DeltaAngle(0f, rawRotEuler.x),
            Mathf.DeltaAngle(0f, rawRotEuler.y),
            Mathf.DeltaAngle(0f, rawRotEuler.z));
        float rawHingeOffset = hingeOpt - _priorHingeAngle;

        // ── Rate limit ──────────────────────────────────────────
        Vector3 dlTrans = rawTransOffset - _prevTransOffset;
        if (dlTrans.magnitude > maxTransPerFrame)
            rawTransOffset = _prevTransOffset + dlTrans.normalized * maxTransPerFrame;

        Vector3 dlRot = rawRotEuler - _prevRotOffset;
        if (dlRot.magnitude > maxRotDegPerFrame)
            rawRotEuler = _prevRotOffset + dlRot.normalized * maxRotDegPerFrame;

        float dlHinge = rawHingeOffset - _prevHingeOffset;
        dlHinge = Mathf.Clamp(dlHinge, -maxHingeDegPerFrame, maxHingeDegPerFrame);
        rawHingeOffset = _prevHingeOffset + dlHinge;

        _prevTransOffset = rawTransOffset;
        _prevRotOffset   = rawRotEuler;
        _prevHingeOffset = rawHingeOffset;

        // ── EMA smoothing ───────────────────────────────────────
        float dt = Mathf.Max(Time.deltaTime, 0.001f);
        if (translationSmoothTau > 0f)
        {
            float alphaT = 1f - Mathf.Exp(-dt / translationSmoothTau);
            _smoothTransOffset = Vector3.Lerp(_smoothTransOffset, rawTransOffset, alphaT);
        }
        else _smoothTransOffset = rawTransOffset;

        if (rotationSmoothTau > 0f)
        {
            float alphaR = 1f - Mathf.Exp(-dt / rotationSmoothTau);
            _smoothRotOffset = Vector3.Lerp(_smoothRotOffset, rawRotEuler, alphaR);
        }
        else _smoothRotOffset = rawRotEuler;

        if (hingeSmoothTau > 0f)
        {
            float alphaH = 1f - Mathf.Exp(-dt / hingeSmoothTau);
            _smoothHingeOffset = Mathf.Lerp(_smoothHingeOffset, rawHingeOffset, alphaH);
        }
        else _smoothHingeOffset = rawHingeOffset;

        currentLambda = _lambda;

        // ── Diagnostics ─────────────────────────────────────────
        _solveCount++;
        float elapsedMs = (Time.realtimeSinceStartup - t0) * 1000f;
        if (_solveCount <= 3 || _solveCount % 30 == 0)
        {
            Debug.Log($"[SparsePoseSolver] #{_solveCount} " +
                $"iters={iterationCount} rmse={finalRMSEReprojPx:F2}px " +
                $"conf={effectiveConfidence:F2} inliers=({baseInlierCount},{forearmInlierCount}) " +
                $"contour=({contourSampleCount},{contourRMSESDF:F3}) " +
                $"tDelta=({debugTransDelta.x:F4},{debugTransDelta.y:F4},{debugTransDelta.z:F4})m " +
                $"rDelta=({debugRotDelta.x:F2},{debugRotDelta.y:F2},{debugRotDelta.z:F2})° " +
                $"hDelta={debugHingeDelta:F2}° λ={_lambda:F3} time={elapsedMs:F1}ms");
        }

        // ── Emit ────────────────────────────────────────────────

        // S3-Fix 2: Cap per-frame base pose deltas. The physical arm base
        // is bolted to a table and does not move. Any solver output suggesting
        // >2mm translation or >1° rotation per frame is measurement noise.
        const float maxBaseTransPerFrame = 0.002f; // 2 mm
        const float maxBaseRotPerFrame   = 1f;     // 1 degree
        _smoothTransOffset = Vector3.ClampMagnitude(_smoothTransOffset, maxBaseTransPerFrame);
        _smoothRotOffset.x = Mathf.Clamp(_smoothRotOffset.x, -maxBaseRotPerFrame, maxBaseRotPerFrame);
        _smoothRotOffset.y = Mathf.Clamp(_smoothRotOffset.y, -maxBaseRotPerFrame, maxBaseRotPerFrame);
        _smoothRotOffset.z = Mathf.Clamp(_smoothRotOffset.z, -maxBaseRotPerFrame, maxBaseRotPerFrame);

        OnPoseOptimized?.Invoke(_smoothTransOffset,
            Quaternion.Euler(_smoothRotOffset), _smoothHingeOffset, effectiveConfidence);
    }

    // ── Gauss-Newton Core ───────────────────────────────────────

    /// <summary>
    /// Iteratively refines T_co and hinge angle to minimize keypoint reprojection error.
    /// Uses Levenberg-Marquardt damping with gain-ratio adaptation.
    /// Returns true if converged; false if the solver could not find a valid step.
    /// </summary>
    private bool SolveGaussNewton(
        KeypointDetectionResult detection,
        Matrix4x4 T_co_init, float hinge_init,
        ref Matrix4x4 T_co_out, ref float hinge_out)
    {
        T_co_out  = T_co_init;
        hinge_out = hinge_init;
        float prevLoss = float.MaxValue;
        bool anyValidStep = false;

        for (int iter = 0; iter < maxIterations; iter++)
        {
            // Build normal equations at current state
            float loss;
            bool haveNormalEquations;
            float[,] H; float[] g;

            if (CanUseGpuNormalEquations(detection))
                haveNormalEquations = BuildNormalEquationsGPU(detection, T_co_out, hinge_out, out H, out g, out loss);
            else
                haveNormalEquations = BuildNormalEquationsCPU(in detection, T_co_out, hinge_out, out H, out g, out loss);

            if (!haveNormalEquations)
            {
                // Not enough valid keypoints to build the system
                break;
            }

            // ── First-solve diagnostic dump (once per run) ───
            if (!_warnedSolverDiag)
            {
                _warnedSolverDiag = true;
                var sb = new System.Text.StringBuilder();
                sb.AppendLine($"[SparsePoseSolver] First-solve diag — iter=0 loss={loss:F3}");
                sb.Append("  H diag: ");
                for (int i = 0; i < 7; i++) sb.Append($"{H[i,i]:F3} ");
                sb.AppendLine();
                sb.Append("  g:      ");
                for (int i = 0; i < 7; i++) sb.Append($"{g[i]:F3} ");
                sb.AppendLine();
                sb.Append($"  hinge={hinge_out:F2}° pivot={hingeLocalPivot} axis={hingeLocalAxis}");
                Debug.Log(sb.ToString());
            }

            // Check convergence
            if (iter == 0) prevLoss = loss;

            // ── Auto-scale initial λ to the problem Hessian scale ─
            // H diagonals are in the millions (raw Jᵀ·J), while the
            // inspector default λ=0.5 is six orders of magnitude too
            // small.  Standard LM: λ₀ = τ · max(diag(H)), τ ≈ 0.002.
            // (reduced from 0.01 — noisy bootstrap keypoints make H ill-conditioned;
            //  less damping gives solver room to move before λ hits maxLambda).
            if (iter == 0 && _lambda < 10f)
            {
                float maxHdiag = 0f;
                for (int i = 0; i < 7; i++)
                    if (H[i, i] > maxHdiag) maxHdiag = H[i, i];
                float autoLambda = 0.002f * maxHdiag;
                if (autoLambda > _lambda)
                {
                    _lambda = autoLambda;
                    Debug.Log($"[SparsePoseSolver] Auto-scaled λ {initialLambda:F2}→{autoLambda:F1} (τ=0.01·max(H_diag)={maxHdiag:F0})");
                }
            }

            // ── Levenberg-Marquardt: try step, check gain ratio ─
            // Inner LM loop: increase λ until we find a step that reduces loss
            float[] trialDelta = new float[7];
            bool stepAccepted = false;
            float bestStepLoss = loss;
            int lmIter = 0;
            const int maxLMIter = 6;

            while (lmIter < maxLMIter)
            {
                lmIter++;

                // Build damped + preconditioned normal equations
                float[,] Hd = (float[,])H.Clone();
                float[]  gd = (float[])g.Clone();

                // LM damping: H += λ·I  (scaled per group)
                float lamT = _lambda;
                float lamZ = _lambda * depthDampingMultiplier; // depth ambiguity needs stronger clamping
                float lamR = _lambda * 0.1f;   // rotation often needs less damping
                // WI-1(2): Hinge damping relative to H[6,6] instead of global λ.
                // Global λ is in the millions (translation scale); hinge H[6,6] is ~3K.
                // Using λ·0.01 would swamp the hinge column with ~10K damping on a 3K Hessian.
                float lamH = Mathf.Max(Hd[6, 6], 1f) * 0.001f;

                Hd[0,0] += lamT; Hd[1,1] += lamT; Hd[2,2] += lamZ;
                Hd[3,3] += lamR; Hd[4,4] += lamR; Hd[5,5] += lamR;
                Hd[6,6] += lamH;

                // WI-2(2): Anchor prior scaled relative to Hessian diagonals.
                // Instead of adding flat +5 (negligible when H ~10⁶, overpowering when H ~10³),
                // add k·H[i,i] so the prior has consistent influence regardless of inlier count.
                // k ≈ 0.001–0.01 gives ~0.1%–1% prior strength relative to the data term.
                // This prevents cumulative rotation drift from bad detections while still
                // allowing legitimate motion when keypoint evidence is strong.
                if (anchorPriorWeight > 0f)
                {
                    float priorRelK = anchorPriorWeight * 0.01f; // relative fraction
                    Hd[0,0] += Mathf.Max(Hd[0, 0], 1f) * priorRelK;
                    Hd[1,1] += Mathf.Max(Hd[1, 1], 1f) * priorRelK;
                    Hd[2,2] += Mathf.Max(Hd[2, 2], 1f) * priorRelK;
                    Hd[3,3] += Mathf.Max(Hd[3, 3], 1f) * priorRelK * 0.1f;
                    Hd[4,4] += Mathf.Max(Hd[4, 4], 1f) * priorRelK * 0.1f;
                    Hd[5,5] += Mathf.Max(Hd[5, 5], 1f) * priorRelK * 0.1f;
                    // WI-1(2): hinge prior relative to H[6,6]
                    Hd[6,6] += Mathf.Max(Hd[6, 6], 1f) * 0.001f;
                }

                // Column preconditioning (Jacobi): D_ii = 1/√(|H_ii| + ε)
                // H' = D·H·D, g' = D·g, solve, δ = D·δ'
                float[] D = new float[7];
                const float eps = 1e-10f;
                for (int i = 0; i < 7; i++)
                    D[i] = 1f / Mathf.Sqrt(Mathf.Abs(Hd[i, i]) + eps);

                // Apply preconditioning
                float[,] Hp = new float[7, 7];
                float[]  gp = new float[7];
                for (int i = 0; i < 7; i++)
                {
                    gp[i] = D[i] * gd[i];
                    for (int j = 0; j < 7; j++)
                        Hp[i, j] = D[i] * Hd[i, j] * D[j];
                }

                // Cholesky solve: Hp · δ' = -gp
                float[] deltaP = SolveCholesky7(Hp, gp);
                if (deltaP == null)
                {
                    // Cholesky failed (not positive definite) — increase damping
                    _lambda *= lambdaUpFactor;
                    if (!_warnedSolverDiag)
                        Debug.Log($"[SparsePoseSolver] Cholesky failed at λ={_lambda:F2} lmIter={lmIter}");
                    continue;
                }

                // Rescale back: δ = D · δ'
                for (int i = 0; i < 7; i++)
                    trialDelta[i] = D[i] * deltaP[i];

                // Cholesky already solved H·δ = -g, so deltaP already points
                // in the Newton descent direction.  Do NOT negate again.

                // ── Apply trial step ─────────────────────────────
                Matrix4x4 T_trial = ApplyTwist(T_co_out,
                    trialDelta[0], trialDelta[1], trialDelta[2],
                    trialDelta[3], trialDelta[4], trialDelta[5]);
                float hingeTrial = hinge_out + trialDelta[6];
                hingeTrial = Mathf.Clamp(hingeTrial, hingeMinAngle, hingeMaxAngle);

                // Evaluate loss at trial state
                float trialLoss;
                bool trialOk = BuildNormalEquationsCPU(in detection, T_trial, hingeTrial,
                    out float[,] _, out float[] _, out trialLoss);
                if (!trialOk)
                {
                    trialLoss = float.MaxValue;
                }

                // Gain ratio: (actual reduction) / (predicted reduction)
                // predicted = -gᵀ·δ - ½·δᵀ·H·δ  (quadratic model)
                float predictedReduction = 0f;
                for (int i = 0; i < 7; i++)
                {
                    predictedReduction -= g[i] * trialDelta[i];
                    for (int j = 0; j < 7; j++)
                        predictedReduction -= 0.5f * trialDelta[i] * H[i, j] * trialDelta[j];
                }
                float actualReduction = loss - trialLoss;
                float gainRatio = (predictedReduction > 1e-10f)
                    ? actualReduction / predictedReduction
                    : 0f;

                // Compute step norms for convergence heuristics
                float tDelta = new Vector3(trialDelta[0], trialDelta[1], trialDelta[2]).magnitude;
                float rDelta = new Vector3(trialDelta[3], trialDelta[4], trialDelta[5]).magnitude;

                // ── Acceptance criteria ──────────────────────────
                // 1. Loss strictly decreased — unambiguous improvement.
                // 2. Step is so tiny that loss change is below floating-point noise
                //    (tDelta < 1e-5 m AND rDelta < 1e-5 rad — essentially zero).
                // 3. Loss barely changed AND predicted reduction was tiny too
                //    (step is at noise floor; don't stall on it).
                bool lossDecreased    = trialLoss < loss;
                bool stepIsTiny       = tDelta < 1e-5f && rDelta < 1e-5f && Mathf.Abs(trialDelta[6]) < 1e-5f;
                bool lossNegligible   = !lossDecreased && predictedReduction < 1e-4f
                                     && Mathf.Abs(actualReduction) < 0.1f;
                bool accepted = lossDecreased || stepIsTiny || lossNegligible;

                // Unconditional first-LM-iteration diagnostic
                if (_warnedSolverDiag && !_warnedLMInnerDiag)
                {
                    _warnedLMInnerDiag = true;
                    Debug.Log($"[SparsePoseSolver] LM-iter0: λ={_lambda:F3} loss={loss:F3} trialLoss={trialLoss:F3} accepted={accepted} " +
                        $"predRed={predictedReduction:F4} actRed={actualReduction:F4} ratio={gainRatio:F4} " +
                        $"tΔ={tDelta*1000f:F2}mm rΔ={rDelta*Mathf.Rad2Deg:F3}° hΔ={trialDelta[6]*Mathf.Rad2Deg:F2}° " +
                        $"ok={trialOk} tiny={stepIsTiny} negl={lossNegligible}");
                }

                if (accepted)
                {
                    // Step accepted
                    T_co_out  = T_trial;
                    hinge_out = hingeTrial;
                    prevLoss  = trialLoss;
                    stepAccepted = true;
                    anyValidStep = true;

                    // Lambda adaptation (Nielsen strategy)
                    if (gainRatio > 0.75f)
                        _lambda = Mathf.Max(_lambda / lambdaDownFactor, minLambda);
                    else if (gainRatio < 0.25f)
                        _lambda *= lambdaUpFactor;
                    // else: keep lambda

                    break; // exit LM inner loop
                }
                else
                {
                    // Step rejected — increase damping (capped)
                    float newLambda = Mathf.Min(_lambda * lambdaUpFactor, maxLambda);
                    // If we're already at maxLambda, further iterations won't help.
                    // The loss landscape is too flat or too noisy — accept the prior.
                    if (_lambda >= maxLambda && newLambda >= maxLambda)
                    {
                        stepAccepted = false;
                        break; // exit inner LM loop — no amount of damping will find a step
                    }
                    _lambda = newLambda;
                }
            }

            if (!stepAccepted && lmIter >= maxLMIter)
            {
                // Could not find a valid step even with max damping
                break;
            }

            // ── Capture debug deltas ──────────────────────────
            debugTransDelta = new Vector3(trialDelta[0], trialDelta[1], trialDelta[2]);
            debugRotDelta   = new Vector3(trialDelta[3] * Mathf.Rad2Deg,
                                          trialDelta[4] * Mathf.Rad2Deg,
                                          trialDelta[5] * Mathf.Rad2Deg);
            debugHingeDelta = trialDelta[6] * Mathf.Rad2Deg;
            iterationCount  = iter + 1;

            // Check overall convergence (norm of last accepted delta)
            float deltaNorm = 0f;
            for (int i = 0; i < 3; i++) deltaNorm += trialDelta[i] * trialDelta[i];
            for (int i = 3; i < 6; i++) deltaNorm += trialDelta[i] * trialDelta[i] * 100f; // rad → scale up
            deltaNorm += trialDelta[6] * trialDelta[6]; // degrees
            deltaNorm = Mathf.Sqrt(deltaNorm);

            if (deltaNorm < convergenceThreshold)
                break;
        }

        // ── λ recovery: reset after too many consecutive failures ──
        if (!anyValidStep)
        {
            _consecutiveFailCount++;
            if (_consecutiveFailCount >= lambdaResetFailCount)
            {
                float oldLambda = _lambda;
                _lambda = initialLambda; // go back to base so auto-scale recalibrates
                _consecutiveFailCount = 0;
                Debug.LogWarning($"[SparsePoseSolver] λ auto-reset after {lambdaResetFailCount} consecutive fails: {oldLambda:F0} → {_lambda:F1}");
            }
        }
        else
        {
            _consecutiveFailCount = 0;
        }

        // WI-3(3): Reset λ to initialLambda on every successful solve so the
        // auto-scale recalibrates to the current Hessian diag each frame, instead
        // of inheriting a runaway λ from a previous near-failure.
        if (anyValidStep)
        {
            _lambda = initialLambda;
        }

        return anyValidStep;
    }

    // ── Normal Equations Builder (GPU path) ─────────────────────

    /// <summary>Whether GPU normal equations can be used this frame.</summary>
    private bool CanUseGpuNormalEquations(KeypointDetectionResult detection)
    {
        return useGpuNormalEquations
            && sparseContourComputeShader != null
            && detection.Keypoints != null
            && detection.Keypoints.Length > 0
            && keypoints != null
            && keypoints.Length > 0;
    }

    /// <summary>
    /// Builds H(7×7) and g(7) on the GPU via SparseContourSample.compute.
    /// Uses groupshared float reduction, one tiny ComputeBuffer readback (~160 bytes).
    /// Called in place of BuildNormalEquationsCPU when GPU is enabled.
    /// </summary>
    private bool BuildNormalEquationsGPU(
        KeypointDetectionResult detection,
        Matrix4x4 T_co, float hingeAngle,
        out float[,] H, out float[] g, out float totalLoss)
    {
        H = new float[7, 7];
        g = new float[7];
        totalLoss = 0f;

        if (!_gpuBuffersReady)
        {
            EnsureGpuBuffers();
            if (!_gpuBuffersReady) return false;
        }

        int nKeypoints = Mathf.Min(keypoints.Length, detection.Keypoints.Length);

        // ── Upload keypoint data ────────────────────────────
        Vector3[] kp3D = new Vector3[nKeypoints];
        uint[]    kpGrp = new uint[nKeypoints];
        Vector2[] kp2D  = new Vector2[nKeypoints];
        float[]   kpCnf = new float[nKeypoints];

        for (int k = 0; k < nKeypoints; k++)
        {
            kp3D[k]  = keypoints[k].localPosition;
            kpGrp[k] = (uint)(keypoints[k].group == KeypointGroup.Forearm ? 1 : 0);
            kp2D[k]  = detection.Keypoints[k];
            kpCnf[k] = detection.Confidences[k];
        }

        _gpuKeypoints3D.SetData(kp3D);
        _gpuKeypointGroups.SetData(kpGrp);
        _gpuDetections2D.SetData(kp2D);
        _gpuConfidences.SetData(kpCnf);

        // ── Upload contour sample data ──────────────────────
        int nContour = contourSamples.Length;
        Vector3[] cs3D  = new Vector3[nContour];
        uint[]    csGrp = new uint[nContour];
        for (int m = 0; m < nContour; m++)
        {
            cs3D[m]  = contourSamples[m].localPosition;
            csGrp[m] = (uint)(contourSamples[m].group == KeypointGroup.Forearm ? 1 : 0);
        }
        _gpuContourSamples3D.SetData(cs3D);
        _gpuContourGroups.SetData(csGrp);

        // ── Set parameters ─────────────────────────────────
        sparseContourComputeShader.SetInt("_NumKeypoints", nKeypoints);
        sparseContourComputeShader.SetInt("_NumContourSamples", nContour);
        sparseContourComputeShader.SetFloat("_MinConfidence", 0f); // CPU caller already filters
        sparseContourComputeShader.SetFloat("_HuberDeltaPx", huberDeltaPx);
        sparseContourComputeShader.SetFloat("_ContourSDFWeight", contourSDFWeight);
        sparseContourComputeShader.SetFloat("_HingeAngle", hingeAngle);
        sparseContourComputeShader.SetVector("_HingeLocalPivot", hingeLocalPivot);
        sparseContourComputeShader.SetVector("_HingeLocalAxis", hingeLocalAxis.normalized);
        sparseContourComputeShader.SetMatrix("_T_co", T_co);
        sparseContourComputeShader.SetVector("_CameraIntrinsics",
            new Vector4(detection.Intrinsics.fx, detection.Intrinsics.fy,
                       detection.Intrinsics.cx, detection.Intrinsics.cy));
        sparseContourComputeShader.SetVector("_CameraTexSize",
            new Vector2(detection.Intrinsics.width, detection.Intrinsics.height));
        sparseContourComputeShader.SetInt("_MinBaseInliers", minBaseInliers);
        sparseContourComputeShader.SetInt("_MinForearmInliers", minForearmInliers);

        // SDF texture
        if (occlusionMaskGen != null && occlusionMaskGen.DistanceField != null)
        {
            var df = occlusionMaskGen.DistanceField;
            sparseContourComputeShader.SetTexture(_gpuKernelIndex, "_SDFTexture", df);
            sparseContourComputeShader.SetInts("_SDFTexSize", df.width, df.height);
            sparseContourComputeShader.SetInt("_SDFMaxDistance", occlusionMaskGen.SdfMaxDistance);
        }
        else
        {
            // No SDF available — zero out contour weight
            sparseContourComputeShader.SetFloat("_ContourSDFWeight", 0f);
        }

        // ── Set buffers ────────────────────────────────────
        sparseContourComputeShader.SetBuffer(_gpuKernelIndex, "_Keypoints3D",       _gpuKeypoints3D);
        sparseContourComputeShader.SetBuffer(_gpuKernelIndex, "_KeypointGroups",    _gpuKeypointGroups);
        sparseContourComputeShader.SetBuffer(_gpuKernelIndex, "_Detections2D",      _gpuDetections2D);
        sparseContourComputeShader.SetBuffer(_gpuKernelIndex, "_Confidences",       _gpuConfidences);
        sparseContourComputeShader.SetBuffer(_gpuKernelIndex, "_ContourSamples3D",  _gpuContourSamples3D);
        sparseContourComputeShader.SetBuffer(_gpuKernelIndex, "_ContourGroups",     _gpuContourGroups);
        sparseContourComputeShader.SetBuffer(_gpuKernelIndex, "_Output",            _gpuOutput);

        // ── Dispatch ───────────────────────────────────────
        sparseContourComputeShader.Dispatch(_gpuKernelIndex, 1, 1, 1);

        // ── Read back ──────────────────────────────────────
        _gpuOutput.GetData(_gpuReadbackFloats);

        // ── Parse output (40 floats) ───────────────────────
        // H[0..27] upper-tri row-major
        for (int i = 0; i < 7; i++)
            for (int j = i; j < 7; j++)
            {
                uint idx = PackHIdxGPU((uint)i, (uint)j);
                H[i, j] = _gpuReadbackFloats[idx];
                H[j, i] = H[i, j];
            }

        for (int i = 0; i < 7; i++)
            g[i] = _gpuReadbackFloats[28 + i];

        totalLoss        = _gpuReadbackFloats[35];
        baseInlierCount  = (int)_gpuReadbackFloats[36];
        forearmInlierCount  = (int)_gpuReadbackFloats[37];
        contourSampleCount  = (int)_gpuReadbackFloats[38];
        contourRMSESDF       = 0f;
        float contourSumSq   = _gpuReadbackFloats[39];
        if (contourSampleCount > 0)
            contourRMSESDF = Mathf.Sqrt(contourSumSq / contourSampleCount);

        // Confidence
        int inlierCount = baseInlierCount + forearmInlierCount;
        if (inlierCount > 0)
            finalRMSEReprojPx = Mathf.Sqrt(2f * totalLoss);
        float inlierRatio = (float)inlierCount / Mathf.Max(nKeypoints, 1);
        float rmseConf   = Mathf.Clamp01(1f - finalRMSEReprojPx / 15f);
        effectiveConfidence = inlierRatio * 0.4f + rmseConf * 0.6f;

        return inlierCount >= 1;
    }

    /// <summary>Matches PackHIdx in the compute shader for 7×7 upper-tri mapping.</summary>
    private static uint PackHIdxGPU(uint r, uint c)
    {
        if (r == 0) return c;
        if (r == 1) return 7 + c - 1;
        if (r == 2) return 13 + c - 2;
        if (r == 3) return 18 + c - 3;
        if (r == 4) return 22 + c - 4;
        if (r == 5) return 25 + c - 5;
        return 27;
    }

    // ── GPU Buffer Management ────────────────────────────────────

    private void EnsureGpuBuffers()
    {
        ReleaseGpuBuffers();

        int nKp = keypoints != null && keypoints.Length > 0
            ? keypoints.Length : 16; // safe minimum
        int nCs = contourSamples != null ? Mathf.Max(contourSamples.Length, 1) : 1;

        _gpuKeypoints3D      = new ComputeBuffer(nKp, 12); // float3
        _gpuKeypointGroups   = new ComputeBuffer(nKp, 4);  // uint
        _gpuDetections2D     = new ComputeBuffer(nKp, 8);  // float2
        _gpuConfidences      = new ComputeBuffer(nKp, 4);  // float
        _gpuContourSamples3D = new ComputeBuffer(nCs, 12); // float3
        _gpuContourGroups    = new ComputeBuffer(nCs, 4);  // uint
        _gpuOutput           = new ComputeBuffer(40, 4);   // float[40]

        _gpuBuffersReady = true;
    }

    private void ReleaseGpuBuffers()
    {
        if (_gpuKeypoints3D != null)      { _gpuKeypoints3D.Release();      _gpuKeypoints3D = null; }
        if (_gpuKeypointGroups != null)   { _gpuKeypointGroups.Release();   _gpuKeypointGroups = null; }
        if (_gpuDetections2D != null)     { _gpuDetections2D.Release();     _gpuDetections2D = null; }
        if (_gpuConfidences != null)      { _gpuConfidences.Release();      _gpuConfidences = null; }
        if (_gpuContourSamples3D != null) { _gpuContourSamples3D.Release(); _gpuContourSamples3D = null; }
        if (_gpuContourGroups != null)    { _gpuContourGroups.Release();    _gpuContourGroups = null; }
        if (_gpuOutput != null)           { _gpuOutput.Release();           _gpuOutput = null; }
        _gpuBuffersReady = false;
    }

    // ── Normal Equations Builder (CPU path) ──────────────────────

    /// <summary>
    /// Builds the 7×7 Hessian H and 7×1 gradient g by accumulating
    /// analytic Jacobian contributions from each inlier keypoint.
    /// Returns false if too few inliers to form a valid system.
    /// </summary>
    private bool BuildNormalEquationsCPU(in KeypointDetectionResult detection,
        Matrix4x4 T_co, float hingeAngle,
        out float[,] H, out float[] g, out float totalLoss)
    {
        H = new float[7, 7];
        g = new float[7];
        totalLoss = 0f;
        int nKeypoints = Mathf.Min(keypoints.Length, detection.Keypoints.Length);
        int inlierCount = 0;
        int baseInliers = 0;
        int forearmInliers = 0;

        // Precompute hinge rotation and its derivative for efficiency
        Quaternion R_hinge = Quaternion.AngleAxis(hingeAngle, hingeLocalAxis);
        Quaternion R_co = T_co.rotation;
        Vector3   t_co = T_co.GetPosition();
        Vector3   scale = PhysicalKeypointScale;
        Vector3   pivotScaled = Vector3.Scale(hingeLocalPivot, scale);

        for (int k = 0; k < nKeypoints; k++)
        {
            float conf = detection.Confidences[k];
            if (conf < keypoints[k].minConfidence) continue;

            Vector2 detectedUV = detection.Keypoints[k];
            if (float.IsNegativeInfinity(detectedUV.x)) continue;
            if (detectedUV.x < 0 || detectedUV.y < 0 ||
                detectedUV.x >= detection.Intrinsics.width ||
                detectedUV.y >= detection.Intrinsics.height)
                continue;

            // ── 3D point in camera space ─────────────────────────
            Vector3 p_local = Vector3.Scale(keypoints[k].localPosition, scale);
            if (keypoints[k].group == KeypointGroup.Forearm)
            {
                // Transform forearm-local point by hinge rotation around the pivot
                Vector3 rel = p_local - pivotScaled;
                p_local = pivotScaled + (R_hinge * rel);
            }

            // Camera-space position: P_cam = R_co * p_local_world + t_co
            // (p_local is in base frame, which is the "world" of T_co)
            Vector3 P_cam = R_co * p_local + t_co;

            if (P_cam.z <= 0.001f) continue; // behind camera

            // ── Project to 2D ────────────────────────────────────
            Vector2 projectedUV = Project3DTo2D(P_cam, detection.Intrinsics);

            // ── Reprojection residual (2D, pixels) ───────────────
            float rx = projectedUV.x - detectedUV.x;
            float ry = projectedUV.y - detectedUV.y;
            float r_norm = Mathf.Sqrt(rx * rx + ry * ry);

            // ── Huber weight ────────────────────────────────────
            float huberWeight;
            if (r_norm <= huberDeltaPx)
                huberWeight = 1f;
            else
                huberWeight = huberDeltaPx / r_norm;

            // ── Loss contribution (Huber) ────────────────────────
            float lossContrib;
            if (r_norm <= huberDeltaPx)
                lossContrib = 0.5f * r_norm * r_norm;
            else
                lossContrib = huberDeltaPx * (r_norm - 0.5f * huberDeltaPx);

            float weight = conf * huberWeight;
            totalLoss += lossContrib * conf;

            inlierCount++;
            if (keypoints[k].group == KeypointGroup.Base) baseInliers++;
            else forearmInliers++;

            // ── Projection Jacobian J_π (2×3) ───────────────────
            float x = P_cam.x, y = P_cam.y, z = P_cam.z;
            float z2 = z * z;
            float fx = detection.Intrinsics.fx;
            float fy = detection.Intrinsics.fy;

            // J_π = [ fx/z,   0,   -fx*x/z² ]
            //       [   0, -fy/z,    fy*y/z² ]
            float Jpi_00 =  fx / z;  float Jpi_01 =  0f;     float Jpi_02 = -fx * x / z2;
            float Jpi_10 =  0f;      float Jpi_11 = -fy / z;  float Jpi_12 =  fy * y / z2;

            // ── Build full 2×7 Jacobian row for this keypoint ───
            // Columns 0-2: ∂u/∂t_i = J_π · e_i = column i of J_π
            // Columns 3-5: ∂u/∂ω_i = J_π · (-[P_cam]×_col_i)
            //              [P_cam]× = [[0,-z,y],[z,0,-x],[-y,x,0]]
            //              -[P_cam]× cols:
            //              col0: (0, -z, y)   (∂P/∂ω_x)
            //              col1: (z, 0, -x)   (∂P/∂ω_y)
            //              col2: (-y, x, 0)   (∂P/∂ω_z)
            // Column 6: ∂u/∂θ = J_π · (R_co · dP_local/dθ)  for forearm, 0 for base

            // Row 0 (u): J[0,i] = Jpi_00 * dP_i.x + Jpi_01 * dP_i.y + Jpi_02 * dP_i.z
            // Row 1 (v): J[1,i] = Jpi_10 * dP_i.x + Jpi_11 * dP_i.y + Jpi_12 * dP_i.z

            float[] Jrow0 = new float[7];
            float[] Jrow1 = new float[7];

            // Translation columns
            Jrow0[0] = Jpi_00; Jrow0[1] = Jpi_01; Jrow0[2] = Jpi_02;
            Jrow1[0] = Jpi_10; Jrow1[1] = Jpi_11; Jrow1[2] = Jpi_12;

            // Rotation columns: -[P_cam]× = [[0,-z,y],[z,0,-x],[-y,x,0]]  (wait, that IS -[P_cam]×)
            // ∂P/∂ω_x = (0, z, -y)  wait no...
            // Let me be very careful.
            // The twist parameterization: T' = exp(ξ̂)·T
            // For small ξ = [δω, δt], P' = (I + [δω]×)·P + δt = P + [δω]×·P + δt
            // So dP/dδω = [P]∂/∂(δω) of [δω]×·P
            // [δω]×·P = δω × P = -P × δω = -[P]×·δω
            // So dP/dδω = -[P]×  (columns are derivatives w.r.t. ω_x, ω_y, ω_z)
            // -[P]× = -[[0,-z,y],[z,0,-x],[-y,x,0]] = [[0,z,-y],[-z,0,x],[y,-x,0]]
            // Column 0 (∂P/∂ω_x): (0, -z,  y)
            // Column 1 (∂P/∂ω_y): ( z,  0, -x)
            // Column 2 (∂P/∂ω_z): (-y,  x,  0)

            // Rot ω_x: dP/dω_x = (0, -z, y)
            Jrow0[3] = Jpi_01 * (-z) + Jpi_02 * y;
            Jrow1[3] = Jpi_11 * (-z) + Jpi_12 * y;

            // Rot ω_y: dP/dω_y = (z, 0, -x)
            Jrow0[4] = Jpi_00 * z + Jpi_02 * (-x);
            Jrow1[4] = Jpi_10 * z + Jpi_12 * (-x);

            // Rot ω_z: dP/dω_z = (-y, x, 0)
            Jrow0[5] = Jpi_00 * (-y) + Jpi_01 * x;
            Jrow1[5] = Jpi_10 * (-y) + Jpi_11 * x;

            // Hinge column (6)
            if (keypoints[k].group == KeypointGroup.Forearm)
            {
                // dP_local/dθ = ω × (R_hinge · (p_local_orig - q)), both scaled
                Vector3 posScaled = Vector3.Scale(keypoints[k].localPosition, scale);
                Vector3 rotatedRel = R_hinge * (posScaled - pivotScaled);
                Vector3 dP_dtheta_local = Vector3.Cross(hingeLocalAxis, rotatedRel);

                // dP_cam/dθ = R_co · dP_local/dθ
                Vector3 dP_dtheta_cam = R_co * dP_dtheta_local;

                Jrow0[6] = Jpi_00 * dP_dtheta_cam.x + Jpi_01 * dP_dtheta_cam.y + Jpi_02 * dP_dtheta_cam.z;
                Jrow1[6] = Jpi_10 * dP_dtheta_cam.x + Jpi_11 * dP_dtheta_cam.y + Jpi_12 * dP_dtheta_cam.z;
            }
            else
            {
                Jrow0[6] = 0f;
                Jrow1[6] = 0f;
            }

            // ── Accumulate into Hessian and gradient ─────────────
            // H += Jᵀ·J·w
            // g += Jᵀ·r·w   (r is the residual, g for minimization: g += Jᵀ·r)
            // Note: we're building H and g for the system H·δ = -g, so g = Jᵀ·r directly
            float wx = weight * rx;
            float wy = weight * ry;

            for (int i = 0; i < 7; i++)
            {
                g[i] += Jrow0[i] * wx + Jrow1[i] * wy;
                for (int j = i; j < 7; j++)
                {
                    float hij = Jrow0[i] * Jrow0[j] * weight +
                                Jrow1[i] * Jrow1[j] * weight;
                    H[i, j] += hij;
                    if (i != j) H[j, i] += hij;
                }
            }
        }

        // ══════════════════════════════════════════════════════════
        // ── Contour SDF term (Phase 4) ────────────────────────
        // ══════════════════════════════════════════════════════════
        // For each contour sample, project to 2D, sample the JFA SDF,
        // and add λ_c · SDF(π(c_m))² to push silhouette points toward edges.
        int nContour = contourSDFWeight > 0f ? contourSamples.Length : 0;
        int nContourValid = 0;
        float contourSumSq = 0f;

        if (nContour > 0 && keypointDetector != null)
        {
            NativeArray<float> sdf;
            int sdfW, sdfH;
            if (!keypointDetector.TryGetCachedSDF(out sdf, out sdfW, out sdfH))
            {
                nContour = 0; // SDF not ready this frame — skip contour term
            }
            else
            {
                // Quick pre-check: sample 4 corners of the SDF.  If all are near 1.0,
                // the distance field is saturated (no edge was detected, JFA produced
                // a flat max-distance field).  Skip contour to avoid Hessian pollution.
                float sdf00 = keypointDetector.SampleSDFBilinear(0f, 0f);
                float sdf10 = keypointDetector.SampleSDFBilinear(sdfW - 1f, 0f);
                float sdf01 = keypointDetector.SampleSDFBilinear(0f, sdfH - 1f);
                float sdf11 = keypointDetector.SampleSDFBilinear(sdfW - 1f, sdfH - 1f);
                float minCorner = Mathf.Min(sdf00, Mathf.Min(sdf10, Mathf.Min(sdf01, sdf11)));
                if (minCorner >= 0.95f)
                {
                    // All corners saturated — SDF provides no gradient, skip.
                    // Suppress once-per-run warning so we don't spam.
                    if (!_warnedSdfSaturated)
                    {
                        _warnedSdfSaturated = true;
                        Debug.LogWarning($"[SparsePoseSolver] Contour SDF saturated (corner min={minCorner:F3}). " +
                            "JFA distance field may not be generated — check OcclusionMaskGenerator.DistanceField.");
                    }
                    nContour = 0;
                }
                else
                {
                    _warnedSdfSaturated = false;
                }
            }

            if (nContour > 0)
            {
                for (int m = 0; m < nContour; m++)
                {
                    var cs = contourSamples[m];

                    // Transform to camera space (with hinge rotation for forearm samples)
                    Vector3 p_local = Vector3.Scale(cs.localPosition, scale);
                    if (cs.group == KeypointGroup.Forearm)
                    {
                        Vector3 rel = p_local - pivotScaled;
                        p_local = pivotScaled + (R_hinge * rel);
                    }
                    Vector3 c_cam = R_co * p_local + t_co;
                    if (c_cam.z <= 0.001f) continue;

                    // Project to 2D pixel coordinates
                    Vector2 c_uv = Project3DTo2D(c_cam, detection.Intrinsics);

                    // Sample the SDF at the projected position (bilinear)
                    // Convert from image UV (0..w, 0..h bottom-left origin) to SDF
                    // texture coords.  The SDF RT matches maskResolution × maskResolution
                    // and uses the same coordinate convention (bottom-left = 0,0).
                    float sdfU = c_uv.x * (float)sdfW / (float)detection.Intrinsics.width;
                    float sdfV = c_uv.y * (float)sdfH / (float)detection.Intrinsics.height;

                    // Clamp to [0, dim-1] before sampling
                    if (sdfU < 0f || sdfU >= sdfW || sdfV < 0f || sdfV >= sdfH)
                        continue;

                    float sdfVal = keypointDetector.SampleSDFBilinear(sdfU, sdfV);

                    // Finite-difference SDF gradient (pixels in SDF texture space)
                    float du = 1f;
                    float dv = 1f;
                    float sdf_px = keypointDetector.SampleSDFBilinear(sdfU + du, sdfV);
                    float sdf_mx = keypointDetector.SampleSDFBilinear(sdfU - du, sdfV);
                    float sdf_py = keypointDetector.SampleSDFBilinear(sdfU, sdfV + dv);
                    float sdf_my = keypointDetector.SampleSDFBilinear(sdfU, sdfV - dv);

                    float gradSDF_u = (sdf_px - sdf_mx) * 0.5f; // ∂SDF/∂u_sdf
                    float gradSDF_v = (sdf_py - sdf_my) * 0.5f; // ∂SDF/∂v_sdf

                    // Scale from SDF-texture pixels to image pixels:
                    // ∂SDF/∂u_img = gradSDF_u · (width_img / width_sdf)
                    // We'll use image-space units throughout for consistency with keypoints.
                    float scaleU = (float)detection.Intrinsics.width  / (float)sdfW;
                    float scaleV = (float)detection.Intrinsics.height / (float)sdfH;
                    gradSDF_u *= scaleU;
                    gradSDF_v *= scaleV;

                    // ── Build 2×7 projection Jacobian for this contour sample ─
                    float x = c_cam.x, y = c_cam.y, z = c_cam.z;
                    float z2 = z * z;
                    float fx = detection.Intrinsics.fx;
                    float fy = detection.Intrinsics.fy;

                    float Jpi_00 =  fx / z;  float Jpi_01 =  0f;     float Jpi_02 = -fx * x / z2;
                    float Jpi_10 =  0f;      float Jpi_11 = -fy / z;  float Jpi_12 =  fy * y / z2;

                    float[] Jrow0 = new float[7];
                    float[] Jrow1 = new float[7];

                    // Translation cols
                    Jrow0[0] = Jpi_00; Jrow0[1] = Jpi_01; Jrow0[2] = Jpi_02;
                    Jrow1[0] = Jpi_10; Jrow1[1] = Jpi_11; Jrow1[2] = Jpi_12;

                    // Rotation cols: dP/dωₓ = (0, -z, y), dP/dω_y = (z, 0, -x), dP/dω_z = (-y, x, 0)
                    Jrow0[3] = Jpi_01 * (-z) + Jpi_02 * y;
                    Jrow1[3] = Jpi_11 * (-z) + Jpi_12 * y;

                    Jrow0[4] = Jpi_00 * z + Jpi_02 * (-x);
                    Jrow1[4] = Jpi_10 * z + Jpi_12 * (-x);

                    Jrow0[5] = Jpi_00 * (-y) + Jpi_01 * x;
                    Jrow1[5] = Jpi_10 * (-y) + Jpi_11 * x;

                    // Hinge column
                    if (cs.group == KeypointGroup.Forearm)
                    {
                        Vector3 csScaled = Vector3.Scale(cs.localPosition, scale);
                        Vector3 rotatedRel = R_hinge * (csScaled - pivotScaled);
                        Vector3 dP_dtheta_local = Vector3.Cross(hingeLocalAxis, rotatedRel);
                        Vector3 dP_dtheta_cam = R_co * dP_dtheta_local;
                        Jrow0[6] = Jpi_00 * dP_dtheta_cam.x + Jpi_01 * dP_dtheta_cam.y + Jpi_02 * dP_dtheta_cam.z;
                        Jrow1[6] = Jpi_10 * dP_dtheta_cam.x + Jpi_11 * dP_dtheta_cam.y + Jpi_12 * dP_dtheta_cam.z;
                    }
                    else
                    {
                        Jrow0[6] = 0f;
                        Jrow1[6] = 0f;
                    }

                    // ── Build 1×7 Jacobian for the SDF residual ─
                    // J_sdf[i] = gradSDF_u · Jrow0[i] + gradSDF_v · Jrow1[i]
                    float[] J_sdf = new float[7];
                    for (int i = 0; i < 7; i++)
                        J_sdf[i] = gradSDF_u * Jrow0[i] + gradSDF_v * Jrow1[i];

                    // ── Accumulate into Hessian and gradient ────
                    float wc = contourSDFWeight;
                    float r = sdfVal;
                    contourSumSq += r * r;
                    totalLoss += 0.5f * wc * r * r;
                    nContourValid++;

                    for (int i = 0; i < 7; i++)
                    {
                        g[i] += J_sdf[i] * r * wc;
                        for (int j = i; j < 7; j++)
                        {
                            float hij = J_sdf[i] * J_sdf[j] * wc;
                            H[i, j] += hij;
                            if (i != j) H[j, i] += hij;
                        }
                    }
                }
            }
        }

        contourSampleCount = nContourValid;
        contourRMSESDF = nContourValid > 0 ? Mathf.Sqrt(contourSumSq / nContourValid) : 0f;

        // ── Fill symmetric lower triangle ────────────────────────
        for (int i = 0; i < 7; i++)
            for (int j = i + 1; j < 7; j++)
                H[j, i] = H[i, j];

        // DO NOT normalize by inlier count — the Jacobi preconditioner
        // already handles inter-DOF scale differences.  Normalization
        // makes H entries tiny, causing the LM damping diagonals to
        // dominate and producing steps of incorrect magnitude that
        // every gain-ratio check rejects.
        int totalContributors = inlierCount + nContourValid;

        // ── Compute diagnostics ──────────────────────────────────
        baseInlierCount    = baseInliers;
        forearmInlierCount = forearmInliers;
        if (inlierCount > 0)
            finalRMSEReprojPx = Mathf.Sqrt(2f * totalLoss / inlierCount);

        // Confidence from inlier ratio and RMSE
        float inlierRatio = (float)inlierCount / Mathf.Max(nKeypoints, 1);
        float rmseConf   = Mathf.Clamp01(1f - finalRMSEReprojPx / 15f); // 0 at 15px, 1 at 0px
        effectiveConfidence = inlierRatio * 0.4f + rmseConf * 0.6f;

        // Require minimum inliers for valid base/forearm updates
        // ── Translation: need minBaseInliers (>=2) ────────────
        // ── Rotation:    need at least 3 base inliers — with 2 points
        //     forming a horizontal line, rotation DOFs are unobservable.
        //     Freeze rotation and solve translation-only in this case.
        const int minBaseInliersForRotation = 3;

        if (baseInliers < minBaseInliers)
        {
            // Not enough base inliers for ANY base update — zero out everything
            for (int i = 0; i < 6; i++)
                g[i] = 0f;
            for (int i = 0; i < 6; i++)
            {
                H[i, i] = Mathf.Max(H[i, i], 100f);
                for (int j = i + 1; j < 6; j++)
                    H[i, j] = H[j, i] = 0f;
            }
        }
        else if (baseInliers < minBaseInliersForRotation)
        {
            // Translation-only fallback: enough points for position but not
            // enough geometric diversity for rotation.  Freeze rotation DOFs
            // and solve 3-DOF translation.
            for (int i = 3; i < 6; i++)
                g[i] = 0f;
            for (int i = 3; i < 6; i++)
            {
                H[i, i] = Mathf.Max(H[i, i], 500f); // very strong rotation clamp
                for (int j = i + 1; j < 6; j++)
                    H[i, j] = H[j, i] = 0f;
            }

            if (!_warnedReducedSolve)
            {
                _warnedReducedSolve = true;
                Debug.Log($"[SparsePoseSolver] Translation-only fallback active: " +
                    $"baseInliers={baseInliers} < {minBaseInliersForRotation} needed for rotation. " +
                    $"Solving 3-DOF position only; rotation clamped to anchor prior.");
            }
        }
        if (forearmInliers < minForearmInliers)
        {
            g[6] = 0f;
            H[6, 6] = Mathf.Max(H[6, 6], 100f);
            for (int j = 0; j < 6; j++)
                H[6, j] = H[j, 6] = 0f;
        }

        // ── Inlier-breakdown diagnostic (once per run) ──────────
        if (!_warnedInlierDiag && inlierCount > 0)
        {
            _warnedInlierDiag = true;
            int nTotal = Mathf.Min(keypoints.Length, detection.Keypoints.Length);
            var sb = new System.Text.StringBuilder();
            sb.AppendLine($"[SparsePoseSolver] Inlier breakdown ({inlierCount}/{nTotal} inliers, loss={totalLoss:F2}):");
            for (int k = 0; k < nTotal; k++)
            {
                float conf = detection.Confidences[k];
                Vector2 uv = detection.Keypoints[k];
                string skip = "";

                if (conf < keypoints[k].minConfidence) skip = "low-conf";
                else if (float.IsNegativeInfinity(uv.x)) skip = "inf-uv";
                else if (uv.x < 0 || uv.y < 0 || uv.x >= detection.Intrinsics.width || uv.y >= detection.Intrinsics.height) skip = "oob";
                else
                {
                    Vector3 p_local = Vector3.Scale(keypoints[k].localPosition, PhysicalKeypointScale);
                    if (keypoints[k].group == KeypointGroup.Forearm)
                    {
                        Vector3 rel = p_local - pivotScaled;
                        p_local = pivotScaled + (Quaternion.AngleAxis(hingeAngle, hingeLocalAxis) * rel);
                    }
                    Vector3 P_cam = T_co.rotation * p_local + T_co.GetPosition();
                    if (P_cam.z <= 0.001f) skip = $"behind-cam(Z={P_cam.z:F3})";
                    else
                    {
                        Vector2 proj = new Vector2(
                            detection.Intrinsics.fx * P_cam.x / P_cam.z + detection.Intrinsics.cx,
                            detection.Intrinsics.height - (detection.Intrinsics.fy * P_cam.y / P_cam.z + detection.Intrinsics.cy));
                        float err = Vector2.Distance(uv, proj);
                        skip = $"inlier err={err:F1}px";
                    }
                }
                sb.AppendLine($"  [{k}] {keypoints[k].name}: det=({uv.x:F0},{uv.y:F0}) c={conf:F2} → {skip}");
            }
            Debug.Log(sb.ToString());
        }

        return inlierCount >= 1;
    }

    // ── Projection ──────────────────────────────────────────────

    /// <summary>
    /// Projects a 3D point in camera space to pixel coordinates,
    /// matching the convention used by CameraFrameProvider.
    /// Image origin is at bottom-left (Unity texture convention).
    /// </summary>
    private static Vector2 Project3DTo2D(Vector3 P_cam, CameraIntrinsics intrin)
    {
        float u = intrin.fx * P_cam.x / P_cam.z + intrin.cx;
        float v = intrin.height - (intrin.fy * P_cam.y / P_cam.z + intrin.cy);
        return new Vector2(u, v);
    }

    // ── Twist Application ───────────────────────────────────────

    /// <summary>
    /// Applies a small se(3) twist to a camera-object transform.
    /// T_new = exp([δω, δt]̂) · T
    /// δω in radians, δt in camera-space meters.
    /// </summary>
    private static Matrix4x4 ApplyTwist(Matrix4x4 T,
        float dtx, float dty, float dtz,
        float dwx, float dwy, float dwz)
    {
        Vector3   dw = new Vector3(dwx, dwy, dwz);
        Vector3   dt = new Vector3(dtx, dty, dtz);
        float   angle = dw.magnitude;
        Quaternion expR;
        Vector3   expT;

        if (angle < 1e-8f)
        {
            expR = Quaternion.identity;
            expT = dt;
        }
        else
        {
            Vector3 axis = dw / angle;
            // Rodrigues rotation
            float c = Mathf.Cos(angle);
            float s = Mathf.Sin(angle);
            expR = new Quaternion(axis.x * s, axis.y * s, axis.z * s, c);

            // V matrix for translation: V = I + (1-c)/θ²·[ω]× + (θ-s)/θ³·[ω]×²
            float oneMinusC = 1f - c;
            float thetaMinusS = angle - s;
            float invTheta2 = 1f / (angle * angle);
            float invTheta3 = invTheta2 / angle;

            // [ω]×·dt
            Vector3 skewDt = Vector3.Cross(axis, dt);

            // [ω]×²·dt = ω × (ω × dt) = ω × skewDt
            Vector3 skew2Dt = Vector3.Cross(axis, skewDt);

            expT = dt + oneMinusC * invTheta2 * skewDt + thetaMinusS * invTheta3 * skew2Dt;
        }

        // T_new = exp(ξ̂) · T
        Quaternion newRot = expR * T.rotation;
        Vector3   newPos = expR * T.GetPosition() + expT;

        return Matrix4x4.TRS(newPos, newRot, Vector3.one);
    }

    // ── Cholesky Solver (7×7) ───────────────────────────────────

    /// <summary>
    /// Solves H · x = -g via Cholesky decomposition (H must be SPD).
    /// Returns x, or null if H is not positive definite.
    /// </summary>
    private static float[] SolveCholesky7(float[,] H, float[] g)
    {
        int n = 7;
        float[,] L = new float[n, n];

        // Cholesky: H = L·Lᵀ
        for (int i = 0; i < n; i++)
        {
            float sum = 0f;
            for (int k = 0; k < i; k++)
                sum += L[i, k] * L[i, k];

            float diag = H[i, i] - sum;
            if (diag <= 0f) return null; // not positive definite
            L[i, i] = Mathf.Sqrt(diag);

            for (int j = i + 1; j < n; j++)
            {
                sum = 0f;
                for (int k = 0; k < i; k++)
                    sum += L[j, k] * L[i, k];
                L[j, i] = (H[j, i] - sum) / L[i, i];
            }
        }

        // Forward substitution: L·y = -g
        float[] y = new float[n];
        for (int i = 0; i < n; i++)
        {
            float sum = 0f;
            for (int k = 0; k < i; k++)
                sum += L[i, k] * y[k];
            y[i] = (-g[i] - sum) / L[i, i];
        }

        // Back substitution: Lᵀ·x = y
        float[] x = new float[n];
        for (int i = n - 1; i >= 0; i--)
        {
            float sum = 0f;
            for (int k = i + 1; k < n; k++)
                sum += L[k, i] * x[k];
            x[i] = (y[i] - sum) / L[i, i];
        }

        return x;
    }

    // ── Keypoint Auto-Generation ────────────────────────────────

    /// <summary>
    /// Auto-fills the keypoints array and hinge geometry from the scene hierarchy.
    /// Works in both Edit mode (via context menu) and Play mode (via Start).
    /// Uses SplatPoseOptimizer references for the robot arm transforms and
    /// GaussianSplatRenderer asset bounds for 3D keypoint positions.
    /// </summary>
    [ContextMenu("Auto-Generate Keypoints From Scene")]
    public void AutoGenerateKeypoints()
    {
        if (keypoints != null && keypoints.Length > 0)
        {
            Debug.Log("[SparsePoseSolver] Keypoints already populated. Overwriting...");
        }

        keypoints = GenerateDefaultKeypointsInternal();
        AutoGenerateContourSamplesHelper();
#if UNITY_EDITOR
        if (keypoints != null)
        {
            UnityEditor.EditorUtility.SetDirty(this);
            Debug.Log($"[SparsePoseSolver] Generated {keypoints.Length} keypoints + {contourSamples?.Length ?? 0} contour samples. Saved to component.");
        }
        else
        {
            Debug.LogWarning("[SparsePoseSolver] Could not auto-generate keypoints. " +
                "Make sure the scene has a SplatPoseOptimizer with baseTransform, hingeTransform, forearmTransform set.");
        }
#endif
    }

    /// <summary>
    /// Auto-fills contour samples from the splat renderer bounds.
    /// Samples N evenly-spaced silhouette points around the XY perimeter
    /// of the base and forearm renderer bounds.
    /// </summary>
    [ContextMenu("Auto-Generate Contour Samples")]
    public void AutoGenerateContourSamples()
    {
        AutoGenerateContourSamplesHelper();
#if UNITY_EDITOR
        UnityEditor.EditorUtility.SetDirty(this);
        Debug.Log($"[SparsePoseSolver] Generated {contourSamples?.Length ?? 0} contour samples. Saved to component.");
#endif
    }

    private void AutoGenerateContourSamplesHelper()
    {
        var optimiser = FindFirstObjectByType<SplatPoseOptimizer>();
        if (optimiser == null || optimiser.baseTransform == null) return;

        Transform baseT = optimiser.baseTransform;
        var list = new System.Collections.Generic.List<ContourSample3D>();

        // Generate for base renderer
        var baseRenderer = baseT.GetComponentInChildren<GaussianSplatting.Runtime.GaussianSplatRenderer>();
        if (baseRenderer != null && baseRenderer.asset != null)
        {
            var asset = baseRenderer.asset;
            Bounds b = new Bounds((asset.boundsMin + asset.boundsMax) * 0.5f, asset.boundsMax - asset.boundsMin);

            // Asset-space → world-space → base-local (same pipeline as KeypointGeometry.AssetPointToBaseLocal)
            Vector3 worldCenter = baseRenderer.transform.TransformPoint(b.center);
            Vector3 c = baseT.InverseTransformPoint(worldCenter);

            // Extents: asset-space → world-space direction → base-local direction → abs per axis
            Vector3 worldExt = baseRenderer.transform.TransformVector(b.extents);
            Vector3 localExt = baseT.InverseTransformVector(worldExt);
            localExt = new Vector3(Mathf.Abs(localExt.x), Mathf.Abs(localExt.y), Mathf.Abs(localExt.z));

            int samples = 48;
            for (int i = 0; i < samples; i++)
            {
                float angle = (float)i / samples * Mathf.PI * 2f;
                Vector3 pt = c + new Vector3(
                    Mathf.Cos(angle) * localExt.x,
                    Mathf.Sin(angle) * localExt.y,
                    0f);
                list.Add(new ContourSample3D { name = $"base_contour_{i}", localPosition = pt, group = KeypointGroup.Base });
            }
        }

        // Generate for forearm renderer
        if (optimiser.forearmTransform != null)
        {
            var forearmRenderer = optimiser.forearmTransform.GetComponentInChildren<GaussianSplatting.Runtime.GaussianSplatRenderer>();
            if (forearmRenderer != null && forearmRenderer.asset != null)
            {
                var asset = forearmRenderer.asset;
                Bounds fb = new Bounds(
                    (asset.boundsMin + asset.boundsMax) * 0.5f,
                    asset.boundsMax - asset.boundsMin);

                // Asset-space → world-space → base-local
                Vector3 worldCenter = forearmRenderer.transform.TransformPoint(fb.center);
                Vector3 c = baseT.InverseTransformPoint(worldCenter);

                Vector3 worldExt = forearmRenderer.transform.TransformVector(fb.extents);
                Vector3 localExt = baseT.InverseTransformVector(worldExt);
                localExt = new Vector3(Mathf.Abs(localExt.x), Mathf.Abs(localExt.y), Mathf.Abs(localExt.z));

                Transform hingeT = optimiser.hingeTransform;
                Vector3 hingeLocal = hingeT != null
                    ? baseT.InverseTransformPoint(hingeT.position)
                    : Vector3.zero;

                int samples = 64;
                for (int i = 0; i < samples; i++)
                {
                    float angle = (float)i / samples * Mathf.PI * 2f;
                    Vector3 pt = c + new Vector3(
                        Mathf.Cos(angle) * localExt.x,
                        Mathf.Sin(angle) * localExt.y,
                        0f);
                    list.Add(new ContourSample3D { name = $"forearm_contour_{i}", localPosition = pt, group = KeypointGroup.Forearm });
                }
            }
        }

        contourSamples = list.ToArray();
        Debug.Log($"[SparsePoseSolver] Auto-generated {contourSamples.Length} contour samples from renderer bounds.");
    }

    private DetectorKeypoint3D[] GenerateDefaultKeypoints()
    {
        return GenerateDefaultKeypointsInternal();
    }

    private DetectorKeypoint3D[] GenerateDefaultKeypointsInternal()
    {
        // Try to inherit from KeypointDetector2D if it has keypoints
        if (keypointDetector != null)
        {
            // KeypointDetector2D's keypoints3D field is private — we can't access it directly.
            // Fall through to auto-generation from SplatPoseOptimizer.
        }

        var optimiser = FindFirstObjectByType<SplatPoseOptimizer>();
        if (optimiser == null || optimiser.baseTransform == null)
        {
            Debug.LogWarning("[SparsePoseSolver] No keypoints configured and no SplatPoseOptimizer for auto-generation. Using defaults.");
            return GetHardcodedDefaultKeypoints();
        }

        Transform baseT = optimiser.baseTransform;
        var list = new System.Collections.Generic.List<DetectorKeypoint3D>();

        var baseRenderer = baseT.GetComponentInChildren<GaussianSplatting.Runtime.GaussianSplatRenderer>();
        if (baseRenderer != null && baseRenderer.asset != null)
        {
            var asset = baseRenderer.asset;
            Bounds b = new Bounds((asset.boundsMin + asset.boundsMax) * 0.5f, asset.boundsMax - asset.boundsMin);
            Vector3 c = KeypointGeometry.AssetPointToBaseLocal(b.center, baseRenderer, baseT);

            // Extents: asset-space → world-space → base-local → abs per axis
            Vector3 worldExt = baseRenderer.transform.TransformVector(b.extents);
            Vector3 extBase = baseT.InverseTransformVector(worldExt);
            extBase = new Vector3(Mathf.Abs(extBase.x), Mathf.Abs(extBase.y), Mathf.Abs(extBase.z));

            list.Add(new DetectorKeypoint3D { name = "base_ctl", localPosition = c + new Vector3(-extBase.x, -extBase.y, 0), minConfidence = 0.3f, group = KeypointGroup.Base });
            list.Add(new DetectorKeypoint3D { name = "base_ctr", localPosition = c + new Vector3( extBase.x, -extBase.y, 0), minConfidence = 0.3f, group = KeypointGroup.Base });
            list.Add(new DetectorKeypoint3D { name = "base_cbl", localPosition = c + new Vector3(-extBase.x,  extBase.y, 0), minConfidence = 0.3f, group = KeypointGroup.Base });
            list.Add(new DetectorKeypoint3D { name = "base_cbr", localPosition = c + new Vector3( extBase.x,  extBase.y, 0), minConfidence = 0.3f, group = KeypointGroup.Base });
        }

        if (optimiser.hingeTransform != null)
        {
            Vector3 hingeLocal = KeypointGeometry.HingePivotBaseLocal(baseT, optimiser.hingeTransform);
            list.Add(new DetectorKeypoint3D { name = "elbow_pivot", localPosition = hingeLocal, minConfidence = 0.25f, group = KeypointGroup.Base });
        }

        if (optimiser.forearmTransform != null)
        {
            var forearmRenderer = optimiser.forearmTransform.GetComponentInChildren<GaussianSplatting.Runtime.GaussianSplatRenderer>();
            if (forearmRenderer != null &&
                KeypointGeometry.TryGetForearmTipBaseLocal(baseT, optimiser.hingeTransform, forearmRenderer, out Vector3 tipLocal))
            {
                list.Add(new DetectorKeypoint3D { name = "forearm_end", localPosition = tipLocal, minConfidence = 0.25f, group = KeypointGroup.Forearm });
            }
        }

        // Pull hinge geometry from SplatPoseOptimizer
        if (optimiser.hingeTransform != null && baseT != null)
        {
            hingeLocalPivot = KeypointGeometry.HingePivotBaseLocal(baseT, optimiser.hingeTransform);
            hingeLocalAxis  = baseT.InverseTransformDirection(optimiser.hingeTransform.right).normalized;
            Debug.Log($"[SparsePoseSolver] Auto-derived hinge: pivot={hingeLocalPivot}, axis={hingeLocalAxis}");
        }

        Debug.Log($"[SparsePoseSolver] Auto-generated {list.Count} keypoints from scene hierarchy.");
        return list.Count > 0 ? list.ToArray() : GetHardcodedDefaultKeypoints();
    }

    private DetectorKeypoint3D[] GetHardcodedDefaultKeypoints()
    {
        return new DetectorKeypoint3D[]
        {
            new DetectorKeypoint3D { name = "base_ctl", localPosition = new Vector3(-0.14f, -0.11f, 0f), minConfidence = 0.3f, group = KeypointGroup.Base },
            new DetectorKeypoint3D { name = "base_ctr", localPosition = new Vector3(0.14f, -0.11f, 0f), minConfidence = 0.3f, group = KeypointGroup.Base },
            new DetectorKeypoint3D { name = "base_cbl", localPosition = new Vector3(-0.21f, 0.95f, 0f), minConfidence = 0.3f, group = KeypointGroup.Base },
            new DetectorKeypoint3D { name = "base_cbr", localPosition = new Vector3(0.18f, 0.95f, 0f), minConfidence = 0.3f, group = KeypointGroup.Base },
            new DetectorKeypoint3D { name = "elbow_pivot", localPosition = new Vector3(0.38f, 0f, 0f), minConfidence = 0.25f, group = KeypointGroup.Base },
            new DetectorKeypoint3D { name = "forearm_end", localPosition = new Vector3(0.38f, 0.26f, -1.53f), minConfidence = 0.25f, group = KeypointGroup.Forearm },
        };
    }

    // ── Gizmo Visualization (Scene View, edit time only) ────────

#if UNITY_EDITOR
    private void OnDrawGizmosSelected()
    {
        if (keypoints == null || keypoints.Length == 0) return;

        // Resolve transforms lazily if not set
        if (gizmoBaseTransform == null)
        {
            var opt = FindFirstObjectByType<SplatPoseOptimizer>();
            if (opt != null) gizmoBaseTransform = opt.baseTransform;
        }
        if (gizmoHingeTransform == null)
        {
            var opt = FindFirstObjectByType<SplatPoseOptimizer>();
            if (opt != null) gizmoHingeTransform = opt.hingeTransform;
        }

        Transform baseT = gizmoBaseTransform;
        if (baseT == null)
        {
            // Fallback: draw in local space at scene origin
            DrawKeypointsLocal();
            return;
        }

        // Collect base corner indices and hinge pivot / forearm tip indices for special rendering
        var baseCorners       = new System.Collections.Generic.List<int>();
        int elbowIdx          = -1;
        var forearmIndices    = new System.Collections.Generic.List<int>();

        for (int i = 0; i < keypoints.Length; i++)
        {
            var kp = keypoints[i];
            if (kp.name.StartsWith("base_c")) baseCorners.Add(i);
            if (kp.name == "elbow_pivot" || kp.name.Contains("elbow")) elbowIdx = i;
            if (kp.group == KeypointGroup.Forearm) forearmIndices.Add(i);
        }

        // ── Draw hinge pivot & axis ─────────────────────────────
        if (gizmoHingeTransform != null)
        {
            Vector3 pivotWorld = gizmoHingeTransform.position;
            Vector3 axisWorld  = gizmoHingeTransform.TransformDirection(hingeLocalAxis);

            Gizmos.color = Color.yellow;
            Gizmos.DrawWireSphere(pivotWorld, 0.015f);
            Gizmos.DrawRay(pivotWorld - axisWorld * 0.15f, axisWorld * 0.3f);
            Handles.Label(pivotWorld + Vector3.up * 0.03f, "Hinge Pivot");
        }

        // ── Draw each keypoint ──────────────────────────────────
        for (int i = 0; i < keypoints.Length; i++)
        {
            var kp  = keypoints[i];
            Vector3 baseLocal = KeypointGeometry.ApplyHingeInBaseLocal(
                kp, 0f, hingeLocalPivot, hingeLocalAxis);
            Vector3 worldPos = baseT.TransformPoint(baseLocal);

            Color kpColor = kp.group == KeypointGroup.Base
                ? new Color(0.2f, 0.7f, 1f)   // cyan-blue for base
                : new Color(1f, 0.4f, 0.1f);  // orange-red for forearm

            Gizmos.color = kpColor;
            float radius = 0.012f;
            if (kp.name.Contains("elbow") || kp.name.Contains("pivot"))
                radius = 0.02f; // bigger sphere for elbow pivot
            Gizmos.DrawSphere(worldPos, radius);

            // Label
            Handles.Label(worldPos + Vector3.up * 0.025f,
                $"{kp.name}\n({kp.group})",
                new GUIStyle(EditorStyles.label)
                {
                    normal = { textColor = kpColor },
                    fontSize = 11,
                    alignment = TextAnchor.MiddleCenter
                });
        }

        // ── Connect base corners as wireframe rectangle ─────────
        if (baseCorners.Count >= 4)
        {
            Gizmos.color = new Color(0.2f, 0.7f, 1f, 0.4f);
            for (int j = 0; j < baseCorners.Count; j++)
            {
                int a = baseCorners[j];
                int b = baseCorners[(j + 1) % baseCorners.Count];
                Gizmos.DrawLine(
                    baseT.TransformPoint(keypoints[a].localPosition),
                    baseT.TransformPoint(keypoints[b].localPosition));
            }
        }

        // ── Link elbow pivot to the base corners ────────────────
        if (elbowIdx >= 0)
        {
            Gizmos.color = new Color(1f, 1f, 0.3f, 0.3f);
            Vector3 elbowWorld = baseT.TransformPoint(keypoints[elbowIdx].localPosition);
            foreach (int cIdx in baseCorners)
                Gizmos.DrawLine(baseT.TransformPoint(keypoints[cIdx].localPosition), elbowWorld);
        }

        // ── Forearm keypoint arc ────────────────────────────────
        // Draw the trajectory each forearm keypoint traces as the hinge rotates,
        // showing why the screw Jacobian ∂u/∂θ works (lever arm = circle radius).
        if (forearmIndices.Count > 0 && gizmoHingeTransform != null && hingeMinAngle < hingeMaxAngle)
        {
            Vector3 pivotLocal = baseT.InverseTransformPoint(gizmoHingeTransform.position);
            Vector3 axisLocal  = hingeLocalAxis.normalized;

            foreach (int fi in forearmIndices)
            {
                var kp = keypoints[fi];
                Vector3 relLocal = kp.localPosition - pivotLocal;
                // Project onto the plane perpendicular to the hinge axis
                Vector3 radial = relLocal - Vector3.Dot(relLocal, axisLocal) * axisLocal;
                float arcRadius = radial.magnitude;

                if (arcRadius < 0.001f) continue;

                // Draw the arc across the hinge range
                int arcSegments = 36;
                float prevAngle = hingeMinAngle;
                Vector3 planeX = radial.normalized;
                Vector3 planeY = Vector3.Cross(axisLocal, planeX).normalized;

                Vector3 prevWorld = baseT.TransformPoint(
                    pivotLocal + planeX * arcRadius * Mathf.Cos(prevAngle * Mathf.Deg2Rad)
                              + planeY * arcRadius * Mathf.Sin(prevAngle * Mathf.Deg2Rad)
                              + Vector3.Dot(relLocal, axisLocal) * axisLocal);

                for (int s = 1; s <= arcSegments; s++)
                {
                    float angle = Mathf.Lerp(hingeMinAngle, hingeMaxAngle, (float)s / arcSegments);
                    Vector3 worldP = baseT.TransformPoint(
                        pivotLocal + planeX * arcRadius * Mathf.Cos(angle * Mathf.Deg2Rad)
                                  + planeY * arcRadius * Mathf.Sin(angle * Mathf.Deg2Rad)
                                  + Vector3.Dot(relLocal, axisLocal) * axisLocal);

                    Gizmos.color = new Color(1f, 0.6f, 0.2f, 0.3f);
                    Gizmos.DrawLine(prevWorld, worldP);
                    prevWorld = worldP;
                }

                // Label the arc radius at the midpoint
                float midAngle = (hingeMinAngle + hingeMaxAngle) * 0.5f;
                Vector3 midWorld = baseT.TransformPoint(
                    pivotLocal + planeX * arcRadius * Mathf.Cos(midAngle * Mathf.Deg2Rad)
                              + planeY * arcRadius * Mathf.Sin(midAngle * Mathf.Deg2Rad)
                              + Vector3.Dot(relLocal, axisLocal) * axisLocal);
                Handles.Label(midWorld + Vector3.up * 0.02f,
                    $"arc r={arcRadius:F3}m",
                    new GUIStyle(EditorStyles.label)
                    {
                        normal = { textColor = new Color(1f, 0.6f, 0.2f) },
                        fontSize = 10,
                        alignment = TextAnchor.MiddleCenter
                    });
            }
        }
    }

    private void DrawKeypointsLocal()
    {
        for (int i = 0; i < keypoints.Length; i++)
        {
            var kp = keypoints[i];
            Gizmos.color = kp.group == KeypointGroup.Base
                ? Color.cyan : Color.red;
            Gizmos.DrawSphere(kp.localPosition, 0.01f);
            Gizmos.color = Color.white;
            Gizmos.DrawRay(kp.localPosition, Vector3.up * 0.005f);
        }
    }
#endif
}

// ── Tracking Backend Enum ───────────────────────────────────────

public enum TrackingBackend
{
    DenseGPU,
    SparseAnalytic
}

// ── Contour Sample Definition ────────────────────────────────────

/// <summary>
/// A 3D point on the robot arm's silhouette used for the sparse contour SDF term.
/// Each sample is projected to 2D and sampled against the JFA distance field;
/// the solver pushes projected silhouette points toward detected edges (SDF→0).
/// </summary>
[System.Serializable]
public struct ContourSample3D
{
    [Tooltip("Human-readable label for debugging.")]
    public string name;

    [Tooltip("Position in the robot base's local coordinate frame.")]
    public Vector3 localPosition;

    [Tooltip("Whether this sample is on the base or forearm (transformed by hinge angle).")]
    public KeypointGroup group;
}
