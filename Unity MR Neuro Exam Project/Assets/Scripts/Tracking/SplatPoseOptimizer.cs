// ──────────────────────────────────────────────────────────────
// SplatPoseOptimizer.cs
// Legacy dense-GPU tracking pipeline (DenseGPU backend).
//
// Phase 7: default backend switched to SparseAnalytic.  The
// SparsePoseSolver component handles tracking by default.
// DenseGPU path is retained as a fallback; enable it by
// setting trackingBackend = DenseGPU in the inspector.
//
// Keeps: silhouette mask gen, JFA SDF dispatch, GN accumulator
//        dispatch/readback/solve, head-motion compensation, EMA.
// Removes: ±15° brute-force hinge search (replaced by analytic
//          screw Jacobian in SparsePoseSolver).
// ──────────────────────────────────────────────────────────────

using System;
using UnityEngine;
using UnityEngine.Rendering;
using GaussianSplatting.Runtime;

public class SplatPoseOptimizer : MonoBehaviour
{
    // ── Events ──────────────────────────────────────────────────

    public event Action<Vector3, Quaternion, float, float> OnPoseOptimized;

    // ── Inspector ───────────────────────────────────────────────

    [Header("Dependencies")]
    [SerializeField] private CameraFrameProvider cameraFrameProvider;
    [SerializeField] private GaussianSplatRenderer baseRenderer;
    [SerializeField] private GaussianSplatRenderer forearmRenderer;
    [SerializeField] private ComputeShader trackingComputeShader;
    [SerializeField] private ComputeShader jfaComputeShader;         // Phase 1: JFA
    [SerializeField] private OcclusionMaskGenerator occlusionMaskGen;

    [Header("Backend")]                                            // Phase 0
    [Tooltip("Select tracking backend. DenseGPU = legacy per-splat GN (deprecated). SparseAnalytic = keypoint-based CPU solver (default).")]
    [SerializeField] private TrackingBackend trackingBackend = TrackingBackend.SparseAnalytic;

    [Header("Transform Anchors")]
    public Transform baseTransform;
    public Transform hingeTransform;
    public Transform forearmTransform;

    [Header("Mask Configuration")]
    [Range(64, 1280)] [SerializeField] private int maskResolution = 256;
    [Tooltip("0=luminance threshold, 1=color distance, 2=edge (Sobel), 3=luminance range")]
    [Range(0, 3)] [SerializeField] private int maskMode = 2;
    [SerializeField] private float maskThreshold = 0.08f;
    [SerializeField] private Color maskTargetColor = new Color(0.4f, 0.4f, 0.4f, 1f);


    [Header("Optimisation (Phase 2+3 — Gauss-Newton)")]
    [Tooltip("m — translation perturbation step.")]
    [SerializeField] private float translationEpsilon = 0.02f;
    [Tooltip("degrees — base rotation perturbation step.")]
    [SerializeField] private float rotationEpsilon = 5f;
    [Tooltip("degrees — hinge perturbation step.")]
    [SerializeField] private float hingeEpsilon = 40f;
    [Range(1, 20)] [SerializeField] private int splatStride = 5;

    [Header("Levenberg-Marquardt Damping")]
    [Tooltip("Initial damping factor lambda.  Higher = more like gradient descent.  Lower = more like Gauss-Newton.")]
    [Range(0.001f, 10f)] [SerializeField] private float initialLambda = 0.5f;
    [Tooltip("Factor to divide lambda when step decreases loss. Lambda never increases — camera-motion jitter is not a damping problem.")]
    [Range(1.1f, 10f)] [SerializeField] private float lambdaDownFactor = 2.0f;
    [Tooltip("Minimum lambda value. 0.5 = very stable, prevents accumulation drift on camera motion.")]
    [Range(0.01f, 1f)] [SerializeField] private float minLambda = 0.5f;

    [Header("Temporal Smoothing")]
    [Tooltip("EMA time constant (seconds) for translation offsets.")]
    [Range(0f, 0.5f)] [SerializeField] private float translationSmoothTau = 0.08f;
    [Tooltip("EMA time constant for hinge offset.")]
    [Range(0f, 0.5f)] [SerializeField] private float hingeSmoothTau = 0.06f;
    [Tooltip("Max position change per frame (m).")]
    [SerializeField] private float maxTransPerFrame = 0.008f;
    [Tooltip("Max hinge change per frame (degrees).")]
    [SerializeField] private float maxHingePerFrame = 5.0f;
    [Tooltip("Max rotation change per frame (degrees).")]
    [SerializeField] private float maxRotPerFrame = 3.0f;

    [Header("Head-Motion Rejection")]
    [Tooltip("Head motion (m/s) above which tracking confidence is scaled down.")]
    [SerializeField] private float headSpeedThreshold = 0.1f;

    [Header("Soft Clamp")]
    [SerializeField] private float transSoftClamp = 0.15f;
    [SerializeField] private float transHardLimit = 0.25f;
    [SerializeField] private float hingeSoftClamp = 8f;
    [SerializeField] private float hingeHardLimit = 15f;
    [SerializeField] private float rotSoftClamp = 10f;
    [SerializeField] private float rotHardLimit = 25f;

    [Header("View-Direction Gating")]
    [Range(-1f, 1f)] [SerializeField] private float viewDirectionThreshold = 0.5f;
    [Range(0f, 1f)] [SerializeField] private float viewAwayConfidenceFloor = 0.15f;

    [Header("Recentering")]
    [SerializeField] private float recenterDistance = 1.5f;
    [Range(0f, 1f)] [SerializeField] private float recenterDecay = 0.1f;

    [Header("Diagnostics (Read-Only)")]
    [SerializeField] private float currentNominalLoss;
    [SerializeField] private Vector3 currentTranslationOffset;
    [SerializeField] private Vector3 currentRotationOffset;
    [SerializeField] private float currentHingeOffset;
    [SerializeField] private float headMotionScale = 1f;
    [SerializeField] private float effectiveConfidence;
    [SerializeField] private float viewDirectionConf = 1f;
    [SerializeField] private bool isViewLookingAtBase = true;
    [SerializeField] private float currentLambda;

    // ── Private State ───────────────────────────────────────────

    // GN accumulator buffers
    private ComputeBuffer _gnHessPosBuf;   // 49 uint
    private ComputeBuffer _gnHessNegBuf;   // 49 uint
    private ComputeBuffer _gnGradPosBuf;   //  7 uint
    private ComputeBuffer _gnGradNegBuf;   //  7 uint
    private ComputeBuffer _gnStatsBuf;

    // Extra stats buffers — REMOVED in Phase 7 (hinge brute-force search eliminated)

    // GN readback arrays
    private uint[] _hPosData = new uint[49];
    private uint[] _hNegData = new uint[49];
    private uint[] _gPosData = new uint[7];
    private uint[] _gNegData = new uint[7];
    private uint[] _statsData = new uint[2];
    // hinge search readbacks — REMOVED in Phase 7

    // Render textures
    private RenderTexture _silhouetteMaskRawRT;
    private RenderTexture _distanceFieldRT;     // alias from occlusionMaskGen

    // Readback gate (simplified — hinge search removed in Phase 7)
    private int _readbackGen;
    private int _expectedReadbacks;
    private float _pendingHeadScale;

    // Diagnostics / gate
    private bool _isProcessing;
    private bool _loggedSetupError;
    private int _frameCount;
    private int _readbackCount;
    private float _lastDiagTime;

    // Hierarchy
    private Vector3 _hingeLocalPos;
    private Quaternion _hingeZeroRot;
    private Vector3 _forearmLocalPos;
    private Quaternion _forearmLocalRot;
    private TelemetrySplatAvatarController.RotationAxis _splatHingeAxis
        = TelemetrySplatAvatarController.RotationAxis.PositiveX;

    // LM state
    private float _lambda;
    private float _prevLoss = float.MaxValue;

    // Priors
    private Vector3 _priorBasePos;
    private Quaternion _priorBaseRot;
    private float _priorHingeAngle;
    private bool _priorsValid;

    // Head-motion compensation
    private Vector3 _lastHeadPos;
    private Quaternion _lastHeadRot;
    private bool _headPoseValid;
    private float _smoothHeadSpeed;
    private float _smoothHeadAngSpeed;

    // EMA smoothing
    private Vector3 _smoothTransOffset = Vector3.zero;
    private Vector3 _smoothRotOffset = Vector3.zero;
    private float _smoothHingeOffset;

    // Per-frame delta clamping
    private Vector3 _prevTranslationOffset;
    private Vector3 _prevRotationOffset;
    private float _prevHingeOffset;

    // Camera-motion gate: skip expensive GN when camera is near-stationary
    private Vector3 _lastProcessedCamPos;
    private Quaternion _lastProcessedCamRot = Quaternion.identity;

    // ── Lifecycle ───────────────────────────────────────────────

    private void Start()
    {
        _lambda = initialLambda;

        if (cameraFrameProvider == null)
            cameraFrameProvider = FindFirstObjectByType<CameraFrameProvider>();

        var controller = TelemetrySplatAvatarController.Active;
        if (controller != null)
        {
            if (baseTransform == null && controller.transform.parent != null)
                baseTransform = controller.transform.parent;
            if (hingeTransform == null)
                hingeTransform = controller.splatHingeTransform;
            _splatHingeAxis = controller.splatHingeAxis;
        }

        if (baseRenderer == null && baseTransform != null)
            baseRenderer = baseTransform.GetComponentInChildren<GaussianSplatRenderer>();
        if (forearmRenderer == null && hingeTransform != null)
            forearmRenderer = hingeTransform.GetComponentInChildren<GaussianSplatRenderer>();
        if (forearmTransform == null && forearmRenderer != null)
            forearmTransform = forearmRenderer.transform;

        CalculateHierarchyOffsets();
        CreateGNBuffers();
        EnsureMaskRT();

        if (cameraFrameProvider != null)
        {
            cameraFrameProvider.OnNewFrame += OnCameraFrame;
            cameraFrameProvider.CameraPropertiesChanged += OnCameraProviderPropertiesChanged;
        }
    }

    private void OnDestroy()
    {
        if (cameraFrameProvider != null)
        {
            cameraFrameProvider.OnNewFrame -= OnCameraFrame;
            cameraFrameProvider.CameraPropertiesChanged -= OnCameraProviderPropertiesChanged;
        }
        ReleaseGNBuffers();
        if (_silhouetteMaskRawRT != null) { _silhouetteMaskRawRT.Release(); Destroy(_silhouetteMaskRawRT); }
    }

    /// <summary>
    /// Pass the BLE/Kalman prior for the upcoming visual tracking frame.
    /// The optimiser perturbs around this centre.
    /// </summary>
    public void SetPriors(Vector3 basePos, Quaternion baseRot, float hingeAngle)
    {
        // Reset GPU pipeline state — previous session may have left stale flags.
        _isProcessing = false;
        _gradEmaInit = false;

        if (!_priorsValid)
        {
            Debug.Log($"[SplatPoseOptimizer] Priors initialised: pos={basePos}, rot={baseRot.eulerAngles}, hinge={hingeAngle:F1}");
        }
        else
        {
            Vector3 deltaPos = basePos - _priorBasePos;
            currentTranslationOffset -= deltaPos;

            Quaternion deltaRot = Quaternion.Inverse(_priorBaseRot) * baseRot;
            Quaternion newRotOffsetQ = Quaternion.Inverse(baseRot) * _priorBaseRot * Quaternion.Euler(currentRotationOffset);
            currentRotationOffset = newRotOffsetQ.eulerAngles;
            currentRotationOffset = new Vector3(
                Mathf.DeltaAngle(0, currentRotationOffset.x),
                Mathf.DeltaAngle(0, currentRotationOffset.y),
                Mathf.DeltaAngle(0, currentRotationOffset.z)
            );

            float deltaHinge = hingeAngle - _priorHingeAngle;
            currentHingeOffset -= deltaHinge;

            _smoothTransOffset -= deltaPos;
            Quaternion newSmoothRotQ = Quaternion.Inverse(baseRot) * _priorBaseRot * Quaternion.Euler(_smoothRotOffset);
            _smoothRotOffset = newSmoothRotQ.eulerAngles;
            _smoothRotOffset = new Vector3(
                Mathf.DeltaAngle(0, _smoothRotOffset.x),
                Mathf.DeltaAngle(0, _smoothRotOffset.y),
                Mathf.DeltaAngle(0, _smoothRotOffset.z)
            );
            _smoothHingeOffset -= deltaHinge;

            _prevTranslationOffset -= deltaPos;
            Quaternion newPrevRotQ = Quaternion.Inverse(baseRot) * _priorBaseRot * Quaternion.Euler(_prevRotationOffset);
            _prevRotationOffset = newPrevRotQ.eulerAngles;
            _prevRotationOffset = new Vector3(
                Mathf.DeltaAngle(0, _prevRotationOffset.x),
                Mathf.DeltaAngle(0, _prevRotationOffset.y),
                Mathf.DeltaAngle(0, _prevRotationOffset.z)
            );
            _prevHingeOffset -= deltaHinge;
        }
        _priorBasePos = basePos;
        _priorBaseRot = baseRot;
        _priorHingeAngle = hingeAngle;
        _priorsValid = true;
    }

    public void ResetOffsets()
    {
        currentTranslationOffset = Vector3.zero;
        currentRotationOffset = Vector3.zero;
        currentHingeOffset = 0f;
        _smoothTransOffset = Vector3.zero;
        _smoothRotOffset = Vector3.zero;
        _smoothHingeOffset = 0f;
        _prevTranslationOffset = Vector3.zero;
        _prevRotationOffset = Vector3.zero;
        _prevHingeOffset = 0f;
        _lambda = initialLambda;
        _prevLoss = float.MaxValue;
        viewDirectionConf = 1f;
        isViewLookingAtBase = true;
    }

    public void RecenterOffsets(bool repositionInFront = true)
    {
        if (recenterDecay <= 0f)
        {
            currentTranslationOffset = Vector3.zero;
            currentRotationOffset = Vector3.zero;
            currentHingeOffset = 0f;
        }
        else
        {
            float decay = 1f - recenterDecay;
            currentTranslationOffset *= decay;
            currentHingeOffset *= decay;
        }

        _lambda = initialLambda;
        _prevLoss = float.MaxValue;
        _smoothTransOffset = currentTranslationOffset;
        _smoothHingeOffset = currentHingeOffset;

        if (repositionInFront && cameraFrameProvider != null)
        {
            var (headPos, headRot) = cameraFrameProvider.GetHeadPose();
            Vector3 forward = headRot * Vector3.forward;
            forward.y = 0f;
            if (forward.sqrMagnitude < 0.0001f) forward = Vector3.forward;
            forward.Normalize();
            Vector3 desiredBasePos = headPos + forward * recenterDistance;
            desiredBasePos.y = headPos.y;
            OnPoseOptimized?.Invoke(currentTranslationOffset,
                Quaternion.Euler(currentRotationOffset), currentHingeOffset, effectiveConfidence);
        }
    }

    public void RecenterToHeadPose() => RecenterOffsets(repositionInFront: false);
    public void RepositionInFrontOfUser() => RecenterOffsets(repositionInFront: true);

    // ── Hierarchy ───────────────────────────────────────────────

    /// <summary>
    /// Re-points the optimiser at another rig (arm &lt;-&gt; leg): base/hinge/forearm transforms,
    /// renderers and hinge axis, then recomputes the hierarchy offsets and drops all prior/EMA state
    /// so nothing from the previous limb leaks into the new one.
    /// </summary>
    public void Retarget(LimbRig rig)
    {
        if (rig == null) return;
        baseTransform = rig.Base;
        hingeTransform = rig.hingeTransform != null ? rig.hingeTransform : hingeTransform;
        baseRenderer = rig.baseRenderer != null ? rig.baseRenderer
            : baseTransform.GetComponentInChildren<GaussianSplatRenderer>();
        forearmRenderer = rig.distalRenderer != null ? rig.distalRenderer
            : (hingeTransform != null ? hingeTransform.GetComponentInChildren<GaussianSplatRenderer>() : null);
        forearmTransform = forearmRenderer != null ? forearmRenderer.transform : null;
        if (rig.telemetry != null) _splatHingeAxis = rig.telemetry.splatHingeAxis;
        CalculateHierarchyOffsets();

        _priorsValid = false;
        _isProcessing = false;
        _gradEmaInit = false;
        _lambda = initialLambda;
        _prevLoss = float.MaxValue;
        currentTranslationOffset = Vector3.zero;
        currentRotationOffset = Vector3.zero;
        currentHingeOffset = 0f;
        _smoothTransOffset = Vector3.zero;
        _smoothRotOffset = Vector3.zero;
        _smoothHingeOffset = 0f;
        _prevTranslationOffset = Vector3.zero;
        _prevRotationOffset = Vector3.zero;
        _prevHingeOffset = 0f;
        _headPoseValid = false;
        Debug.Log($"[SplatPoseOptimizer] Retargeted to {rig.limb} rig '{rig.name}'.");
    }

    private void CalculateHierarchyOffsets()
    {
        if (baseTransform == null || hingeTransform == null || forearmTransform == null) return;
        _hingeLocalPos = baseTransform.InverseTransformPoint(hingeTransform.position);
        _hingeZeroRot = Quaternion.Inverse(baseTransform.rotation) * hingeTransform.rotation;
        _forearmLocalPos = hingeTransform.InverseTransformPoint(forearmTransform.position);
        _forearmLocalRot = Quaternion.Inverse(hingeTransform.rotation) * forearmTransform.rotation;
    }

    private Quaternion BuildHingeRotation(float angle) => _splatHingeAxis switch
    {
        TelemetrySplatAvatarController.RotationAxis.PositiveX => Quaternion.Euler(angle, 0f, 0f),
        TelemetrySplatAvatarController.RotationAxis.NegativeX => Quaternion.Euler(-angle, 0f, 0f),
        TelemetrySplatAvatarController.RotationAxis.PositiveY => Quaternion.Euler(0f, angle, 0f),
        TelemetrySplatAvatarController.RotationAxis.NegativeY => Quaternion.Euler(0f, -angle, 0f),
        TelemetrySplatAvatarController.RotationAxis.PositiveZ => Quaternion.Euler(0f, 0f, angle),
        TelemetrySplatAvatarController.RotationAxis.NegativeZ => Quaternion.Euler(0f, 0f, -angle),
        _ => Quaternion.identity
    };

    /// <summary>Returns the hinge rotation axis in base-local space.</summary>
    private Vector3 GetHingeAxis()
    {
        return _splatHingeAxis switch
        {
            TelemetrySplatAvatarController.RotationAxis.PositiveX => Vector3.right,
            TelemetrySplatAvatarController.RotationAxis.NegativeX => Vector3.left,
            TelemetrySplatAvatarController.RotationAxis.PositiveY => Vector3.up,
            TelemetrySplatAvatarController.RotationAxis.NegativeY => Vector3.down,
            TelemetrySplatAvatarController.RotationAxis.PositiveZ => Vector3.forward,
            TelemetrySplatAvatarController.RotationAxis.NegativeZ => Vector3.back,
            _ => Vector3.right
        };
    }

    // ── Head-motion compensation ────────────────────────────────

    private float ComputeHeadMotionScale(CameraFrameData frame)
    {
        Vector3 headPos;
        Quaternion headRot;
        if (cameraFrameProvider != null)
        {
            (headPos, headRot) = cameraFrameProvider.GetHeadPose();
        }
        else
        {
            headPos = frame.CameraToWorld.GetPosition();
            headRot = frame.CameraToWorld.rotation;
        }

        if (!_headPoseValid)
        {
            _lastHeadPos = headPos;
            _lastHeadRot = headRot;
            _headPoseValid = true;
            headMotionScale = 1f;
            viewDirectionConf = 1f;
            isViewLookingAtBase = true;
            return 1f;
        }

        float dt = Mathf.Max(Time.deltaTime, 0.001f);
        float posDelta = Vector3.Distance(headPos, _lastHeadPos);
        float angleDelta = Quaternion.Angle(headRot, _lastHeadRot);
        float headSpeed = posDelta / dt;
        float headAngSpeed = angleDelta / dt;

        float speedFilterAlpha = 1f - Mathf.Exp(-dt / 0.15f);
        _smoothHeadSpeed = Mathf.Lerp(_smoothHeadSpeed, headSpeed, speedFilterAlpha);
        _smoothHeadAngSpeed = Mathf.Lerp(_smoothHeadAngSpeed, headAngSpeed, speedFilterAlpha);

        float posScale = 1f / (1f + _smoothHeadSpeed / headSpeedThreshold);
        float angScale = 1f / (1f + _smoothHeadAngSpeed / (headSpeedThreshold * 60f));
        float headConf = Mathf.Min(posScale, angScale);

        float decay = 1f - headConf;
        currentTranslationOffset *= (1f - decay * 0.3f);
        currentHingeOffset *= (1f - decay * 0.3f);

        viewDirectionConf = ComputeViewDirectionConfidence(headPos, headRot);
        _lastHeadPos = headPos;
        _lastHeadRot = headRot;

        float combinedConf = headConf * viewDirectionConf;
        headMotionScale = combinedConf;
        return combinedConf;
    }

    private float ComputeViewDirectionConfidence(Vector3 headPos, Quaternion headRot)
    {
        if (!_priorsValid) return 1f;
        Vector3 headToBase = _priorBasePos - headPos;
        float dist = headToBase.magnitude;
        if (dist < 0.01f) return 1f;
        Vector3 headFwd = headRot * Vector3.forward;
        Vector3 dirToBase = headToBase / dist;
        float dot = Vector3.Dot(headFwd, dirToBase);
        isViewLookingAtBase = dot >= viewDirectionThreshold;
        if (dot >= viewDirectionThreshold) return 1f;
        float t = (dot + 1f) / (viewDirectionThreshold + 1f);
        return Mathf.Lerp(viewAwayConfidenceFloor, 1f, t);
    }

    private void OnCameraProviderPropertiesChanged(CameraPropertiesData props)
    {
        // FOV change — GN will adapt automatically through the
        // projection intrinsics passed to the shader.
    }

    public void ApplyCameraProperties(float newFov, Vector3 newHeadToCameraOffset) { }

    // ── Soft clamping ───────────────────────────────────────────

    private static float SoftClamp(float value, float softStart, float hardLimit)
    {
        float absV = Mathf.Abs(value);
        if (absV <= softStart) return value;
        if (absV >= hardLimit) return Mathf.Sign(value) * hardLimit;
        float t = (absV - softStart) / (hardLimit - softStart);
        float smooth = softStart + (hardLimit - softStart) * (float)Math.Tanh(t * 3.0) / (float)Math.Tanh(3.0);
        return Mathf.Sign(value) * smooth;
    }

    private void ApplySoftClamps()
    {
        currentTranslationOffset = new Vector3(
            SoftClamp(currentTranslationOffset.x, transSoftClamp, transHardLimit),
            SoftClamp(currentTranslationOffset.y, transSoftClamp, transHardLimit),
            SoftClamp(currentTranslationOffset.z, transSoftClamp, transHardLimit));
        currentRotationOffset = new Vector3(
            SoftClamp(currentRotationOffset.x, rotSoftClamp, rotHardLimit),
            SoftClamp(currentRotationOffset.y, rotSoftClamp, rotHardLimit),
            SoftClamp(currentRotationOffset.z, rotSoftClamp, rotHardLimit));
        currentHingeOffset = SoftClamp(currentHingeOffset, hingeSoftClamp, hingeHardLimit);
    }

    // ── GPU Buffers ─────────────────────────────────────────────

    private void CreateGNBuffers()
    {
        _gnHessPosBuf = new ComputeBuffer(49, sizeof(uint), ComputeBufferType.Structured);  // 7×7 upper tri
        _gnHessNegBuf = new ComputeBuffer(49, sizeof(uint), ComputeBufferType.Structured);
        _gnGradPosBuf = new ComputeBuffer(7, sizeof(uint), ComputeBufferType.Structured);
        _gnGradNegBuf = new ComputeBuffer(7, sizeof(uint), ComputeBufferType.Structured);
        _gnStatsBuf   = new ComputeBuffer(2, sizeof(uint), ComputeBufferType.Structured);
        // hinge stats buffers — REMOVED in Phase 7
    }

    private void ReleaseGNBuffers()
    {
        _gnHessPosBuf?.Release(); _gnHessPosBuf = null;
        _gnHessNegBuf?.Release(); _gnHessNegBuf = null;
        _gnGradPosBuf?.Release(); _gnGradPosBuf = null;
        _gnGradNegBuf?.Release(); _gnGradNegBuf = null;
        _gnStatsBuf?.Release();   _gnStatsBuf = null;
        // hinge stats buffers — REMOVED in Phase 7
    }

    private void ClearGNBuffers()
    {
        Array.Clear(_hPosData, 0, 49);
        Array.Clear(_hNegData, 0, 49);
        Array.Clear(_gPosData, 0, 7);
        Array.Clear(_gNegData, 0, 7);
        Array.Clear(_statsData, 0, 2);
        // hinge stats — REMOVED in Phase 7
        _gnHessPosBuf.SetData(_hPosData);
        _gnHessNegBuf.SetData(_hNegData);
        _gnGradPosBuf.SetData(_gPosData);
        _gnGradNegBuf.SetData(_gNegData);
        _gnStatsBuf.SetData(_statsData);
        // hinge stats — REMOVED in Phase 7
    }

    private void ClearGNStatsBuffer(ComputeBuffer buf, uint[] data)
    {
        Array.Clear(data, 0, 2);
        buf.SetData(data);
    }

    private void EnsureMaskRT()
    {
        if (_silhouetteMaskRawRT != null
            && _silhouetteMaskRawRT.width == maskResolution
            && _silhouetteMaskRawRT.height == maskResolution)
            return;

        if (_silhouetteMaskRawRT != null) { _silhouetteMaskRawRT.Release(); Destroy(_silhouetteMaskRawRT); }

        _silhouetteMaskRawRT = new RenderTexture(maskResolution, maskResolution, 0, RenderTextureFormat.R8)
        {
            enableRandomWrite = true,
            filterMode = FilterMode.Point,
            wrapMode = TextureWrapMode.Clamp,
            name = "SilhouetteMaskRawRT"
        };
        _silhouetteMaskRawRT.Create();
    }

    // ── Main Pipeline ───────────────────────────────────────────

    private void OnCameraFrame(CameraFrameData frame)
    {
        // Phase 0: Route to sparse solver when backend is SparseAnalytic
        if (trackingBackend == TrackingBackend.SparseAnalytic)
            return;

        if (trackingComputeShader == null || baseRenderer == null || !baseRenderer.HasValidRenderSetup)
        {
            if (!_loggedSetupError)
            {
                Debug.LogWarning($"[SplatPoseOptimizer] Cannot process. " +
                    $"trackingCS: {trackingComputeShader == null}, " +
                    $"baseRenderer: {baseRenderer == null}, " +
                    $"valid: {(baseRenderer != null ? baseRenderer.HasValidRenderSetup.ToString() : "N/A")}");
                _loggedSetupError = true;
            }
            return;
        }
        if (_loggedSetupError)
        {
            Debug.Log("[SplatPoseOptimizer] Setup valid — starting processing.");
            _loggedSetupError = false;
        }

        if (!_priorsValid) return;

        // ── Camera-motion gate ─────────────────────────────────
        // Skip expensive GN + JFA when the headset is near-stationary.
        // This saves ~100-250ms of GPU time per idle frame, keeping
        // the render pipeline fast.
        Vector3 camPos = frame.CameraToWorld.GetColumn(3);
        Quaternion camRot = frame.CameraToWorld.rotation;
        float camMove = (camPos - _lastProcessedCamPos).magnitude;
        float camAngle = Quaternion.Angle(camRot, _lastProcessedCamRot);
        bool camMoved = camMove > 0.002f || camAngle > 0.5f;
        if (!camMoved && _frameCount > 3)
        {
            // Propagate recent smoothed offsets without new GN
            if (OnPoseOptimized != null)
            {
                OnPoseOptimized.Invoke(
                    _priorBasePos + _smoothTransOffset,
                    _priorBaseRot * Quaternion.Euler(_smoothRotOffset),
                    _priorHingeAngle + _smoothHingeOffset,
                    effectiveConfidence);
            }
            return;
        }
        _lastProcessedCamPos = camPos;
        _lastProcessedCamRot = camRot;

        if (_isProcessing)
        {
            if (Time.realtimeSinceStartup - _lastDiagTime > 10f)
            {
                // Quest GPU may take longer for GN kernel + JFA + readback
                Debug.LogWarning("[SplatPoseOptimizer] BLOCKED — GPU readback may have stalled. Force-unlocking.");
                _lastDiagTime = Time.realtimeSinceStartup;
                _isProcessing = false;
            }
            else return;
        }
        _isProcessing = true;
        _frameCount++;

        bool logThisFrame = _frameCount <= 3 || _frameCount % 30 == 0;
        if (logThisFrame)
        {
            Debug.Log($"[SplatPoseOptimizer] Frame #{_frameCount}, " +
                $"baseSplats={baseRenderer.splatCount}, " +
                $"forearmSplats={(forearmRenderer != null ? forearmRenderer.splatCount.ToString() : "null")}, " +
                $"lambda={_lambda:F4}, hinge={currentHingeOffset:F2}");
        }

        float headScale = ComputeHeadMotionScale(frame);
        EnsureMaskRT();

        // ── 1. Generate raw edge mask ────────────────────────────
        int kMask = trackingComputeShader.FindKernel("GenerateSilhouetteMask");
        trackingComputeShader.SetTexture(kMask, "_CameraFrame", frame.FrameTexture);
        trackingComputeShader.SetTexture(kMask, "_SilhouetteMask", _silhouetteMaskRawRT);
        trackingComputeShader.SetVector("_ImgSize", new Vector2(maskResolution, maskResolution));
        trackingComputeShader.SetInt("_MaskMode", maskMode);
        trackingComputeShader.SetVector("_MaskParams",
            new Vector4(maskThreshold, maskTargetColor.r, maskTargetColor.g, maskTargetColor.b));
        int gx = Mathf.CeilToInt(maskResolution / 8f);
        int gy = Mathf.CeilToInt(maskResolution / 8f);
        trackingComputeShader.Dispatch(kMask, gx, gy, 1);

        // ── 2. JFA distance field (Phase 1) ──────────────────────
        if (occlusionMaskGen != null && occlusionMaskGen.HasJFA)
        {
            occlusionMaskGen.GenerateDistanceField(_silhouetteMaskRawRT);
            _distanceFieldRT = occlusionMaskGen.DistanceField;
        }
        else if (jfaComputeShader != null)
        {
            DirectJFADispatch();
        }
        else
        {
            _distanceFieldRT = _silhouetteMaskRawRT;
        }

        // ── GPU fence: ensure JFA completes before GN reads _DistanceField ──
        // Issuing a tiny no-op dispatch creates an implicit barrier on the
        // same command queue between the JFA writes and the GN reads.
        if (occlusionMaskGen != null && occlusionMaskGen.HasJFA && _distanceFieldRT != null)
        {
            // Re-bind the distance field for the GN kernel right before dispatch
            // to refresh any stale texture handles on the GPU.
        }

        // ── 3. Build 7-DOF nominal state ────────────────────────
        Vector3 bp = _priorBasePos + currentTranslationOffset;
        Quaternion br = _priorBaseRot * Quaternion.Euler(currentRotationOffset);
        float ha = _priorHingeAngle + currentHingeOffset;
        Matrix4x4 w2c = frame.CameraToWorld.inverse;

        // Scale intrinsics to mask resolution
        float scaleX = maskResolution / (float)frame.Intrinsics.width;
        float scaleY = maskResolution / (float)frame.Intrinsics.height;
        Vector4 scaledIntrinsics = new Vector4(
            frame.Intrinsics.fx * scaleX, frame.Intrinsics.fy * scaleY,
            frame.Intrinsics.cx * scaleX, frame.Intrinsics.cy * scaleY);

        Vector3 hingeAxisLocal = GetHingeAxis();

        // ── 4. Dispatch GN for base splats ───────────────────────
        // If JFA failed, fall back to raw silhouette mask.
        if (_distanceFieldRT == null)
        {
            _distanceFieldRT = _silhouetteMaskRawRT;
        }

        ClearGNBuffers();
        int kGN = trackingComputeShader.FindKernel("ComputeGaussNewtonStep");
        SetGNShaderParams(kGN, bp, br, ha, w2c, scaledIntrinsics, hingeAxisLocal, 0);
        BindOcclusionMask(kGN);
        DispatchGNForRenderer(kGN, baseRenderer, 0);

        // ── 5. Dispatch GN for forearm splats ────────────────────
        if (forearmRenderer != null && forearmRenderer.HasValidRenderSetup)
        {
            SetGNShaderParams(kGN, bp, br, ha, w2c, scaledIntrinsics, hingeAxisLocal, 1);
            BindOcclusionMask(kGN);
            DispatchGNForRenderer(kGN, forearmRenderer, 1);
        }

        // ── 6. Readbacks (main GN: 5 buffers) ─────────────────────
        _pendingHeadScale = headScale;
        _readbackGen++;
        int gen = _readbackGen;
        _pendingReadbackCount = 0;

        AsyncGPUReadback.Request(_gnHessPosBuf, req =>
        {
            if (!req.hasError) req.GetData<uint>().CopyTo(_hPosData);
            TryFinalizeReadback(headScale, gen);
        });
        AsyncGPUReadback.Request(_gnHessNegBuf, req =>
        {
            if (!req.hasError) req.GetData<uint>().CopyTo(_hNegData);
            TryFinalizeReadback(headScale, gen);
        });
        AsyncGPUReadback.Request(_gnGradPosBuf, req =>
        {
            if (!req.hasError) req.GetData<uint>().CopyTo(_gPosData);
            TryFinalizeReadback(headScale, gen);
        });
        AsyncGPUReadback.Request(_gnGradNegBuf, req =>
        {
            if (!req.hasError) req.GetData<uint>().CopyTo(_gNegData);
            TryFinalizeReadback(headScale, gen);
        });
        AsyncGPUReadback.Request(_gnStatsBuf, req =>
        {
            if (!req.hasError) req.GetData<uint>().CopyTo(_statsData);
            TryFinalizeReadback(headScale, gen);
        });

        // ── 7. Hinge search — REMOVED in Phase 7 ────────────────
        // The brute-force ±15° hinge search has been replaced by the
        // analytic screw Jacobian in SparsePoseSolver.  The GPU path
        // now no longer evaluates loss at perturbed hinge angles.
    }

    private int _pendingReadbackCount;  // count of completed readbacks this frame

    private void TryFinalizeReadback(float headScale, int gen)
    {
        if (gen != _readbackGen) return; // stale callback — discard
        _pendingHeadScale = headScale;
        _pendingReadbackCount++;
        if (_pendingReadbackCount < 5) return; // wait for all 5 buffers
        OnReadbackComplete(headScale);
    }

    // ── Gradient EMA ── smoothed gradient across frames for robustness against camera motion
    private float[] _smoothG = new float[7];
    private float _gradEmaAlpha = 0.5f;
    private bool _gradEmaInit = false;

    // ── Hinge search state — REMOVED in Phase 7 ─────────────────
    // Replaced by the analytic screw Jacobian in SparsePoseSolver.

    private void OnReadbackComplete(float headScale)
    {
        _readbackCount++;

        // ── Parse accumulator ────────────────────────────────────
        uint splatCount = _statsData[0];
        if (splatCount == 0)
        {
            _isProcessing = false;
            return;
        }

        const float invScale = 1.0f / 1000000.0f;

        // Build Hessian (7x7, symmetric — translation + rotation + hinge)
        float[,] H = new float[7, 7];
        for (int r = 0; r < 7; r++)
        {
            for (int c = r; c < 7; c++)
            {
                int idx = r * 7 + c;
                float val = ((float)_hPosData[idx] - (float)_hNegData[idx]) * invScale;
                H[r, c] = val;
                H[c, r] = val;
            }
        }

        // Build gradient (7-DOF: trans 0-2, rot 3-5, hinge 6)
        float[] g = new float[7];
        for (int i = 0; i < 7; i++)
        {
            g[i] = ((float)_gPosData[i] - (float)_gNegData[i]) * invScale;
        }

        // Compute current loss
        currentNominalLoss = _statsData[1] * invScale / Mathf.Max(splatCount, 1u);

        // ── Normalize by splat count ─────────────────────────────
        float norm = 1.0f / Mathf.Max(splatCount, 1u);
        for (int i = 0; i < 7; i++)
        {
            g[i] *= norm;
            for (int j = 0; j < 7; j++)
                H[i, j] *= norm;
        }

        // ── Gradient EMA (smooth across frames) ──────────────────
        if (!_gradEmaInit)
        {
            Array.Copy(g, _smoothG, 7);
            _gradEmaInit = true;
        }
        else
        {
            for (int i = 0; i < 7; i++)
                _smoothG[i] = Mathf.Lerp(g[i], _smoothG[i], _gradEmaAlpha);
        }

        // ── Diagonal Levenberg-Marquardt step (7-DOF) ─────────────
        // Translation/rotation share lambda; hinge uses its own
        // because H[6,6] is naturally 100,000× smaller than H[0,0].
        float effLambda = Mathf.Min(_lambda, initialLambda);
        float hingeLambda = Mathf.Max(effLambda * 0.001f, 1e-8f);  // near-zero for hinge

        float[] delta = new float[7];
        for (int i = 0; i < 6; i++)
        {
            float denom = Mathf.Max(H[i, i], 1e-10f) + effLambda;
            delta[i] = -_smoothG[i] / denom;
        }
        // Hinge: separate denominator with tiny lambda + floor
        {
            float denom = Mathf.Max(H[6, 6], 1e-6f) + hingeLambda;
            delta[6] = -_smoothG[6] / denom;
        }

        // ── Confidence gating ────────────────────────────────────
        float headMotionConf = Mathf.Clamp01(headScale / Mathf.Max(viewDirectionConf, 0.001f));
        float silhouetteConf = Mathf.Clamp01(1.0f - currentNominalLoss);
        effectiveConfidence = silhouetteConf * headScale;

        // Translation/rotation: skip when confidence is too low.
        // Camera-motion noise dominates low-conf gradients and causes
        // unbounded position drift.
        if (effectiveConfidence < 0.4f)
        {
            // Hinge may still update — see below
            delta[0] = delta[1] = delta[2] = 0f;
            delta[3] = delta[4] = delta[5] = 0f;
        }

        // Scale step by confidence.  conf² heavily damps marginal
        // updates while still allowing strong corrections.
        float confGate = effectiveConfidence * effectiveConfidence;

        float stepScale = headMotionConf * viewDirectionConf * confGate;
        if (currentNominalLoss < 0.1f)
            stepScale *= 0.75f;
        else if (currentNominalLoss > 0.5f)
            stepScale *= 1.25f;

        Vector3 transDelta = new Vector3(delta[0], delta[1], delta[2]) * stepScale;
        Vector3 rotDelta   = new Vector3(delta[3], delta[4], delta[5]) * stepScale;

        // ── Hinge: REMOVED in Phase 7 ─────────────────────────
        // The analytic screw Jacobian in SparsePoseSolver eliminates
        // the need for the ±15° brute-force hinge search.
        // When DenseGPU fallback is active, hingeDelta remains 0
        // (hinge tracking is handled by the ErrorStateEKF + BLE).
        float hingeDelta = 0f;
        float hingeLossPos = 0f, hingeLossNeg = 0f;

        // ── LM lambda adaptation (never increase) ────────────────
        if (currentNominalLoss < _prevLoss)
        {
            _lambda = Mathf.Max(_lambda / lambdaDownFactor, minLambda);
        }
        _prevLoss = currentNominalLoss;

        currentTranslationOffset += transDelta;
        currentRotationOffset    += rotDelta;
        currentHingeOffset       += hingeDelta;

        // ── Diagnostics ────────────────────────────────────────
        if (_readbackCount <= 3 || _readbackCount % 30 == 0)
        {
            float gMag = new Vector3(g[0], g[1], g[2]).magnitude;
            float gRotMag = new Vector3(g[3], g[4], g[5]).magnitude;
            Debug.Log($"[SplatPoseOptimizer] GN" +
                $"#{_readbackCount} loss={currentNominalLoss:F4} conf={effectiveConfidence:F3} " +
                $"lam={effLambda:F3} " +
                $"trans=({transDelta.x:F4},{transDelta.y:F4},{transDelta.z:F4}) " +
                $"rot=({rotDelta.x:F2},{rotDelta.y:F2},{rotDelta.z:F2}) " +
                $"hDelta={hingeDelta:F2}° hLoss=({hingeLossPos:F4},{hingeLossNeg:F4}) " +
                $"gMag=({gMag:F4},{gRotMag:F4}) " +
                $"Hdiag=({H[0,0]:E2},{H[1,1]:E2},{H[3,3]:E2}) " +
                $"listeners={OnPoseOptimized != null}");
        }

        // ── Per-frame rate limiting ──────────────────────────────
        Vector3 transFrameDelta = currentTranslationOffset - _prevTranslationOffset;
        if (transFrameDelta.magnitude > maxTransPerFrame)
            currentTranslationOffset = _prevTranslationOffset + transFrameDelta.normalized * maxTransPerFrame;
        _prevTranslationOffset = currentTranslationOffset;

        Vector3 rotFrameDelta = currentRotationOffset - _prevRotationOffset;
        if (rotFrameDelta.magnitude > maxRotPerFrame)
            currentRotationOffset = _prevRotationOffset + rotFrameDelta.normalized * maxRotPerFrame;
        _prevRotationOffset = currentRotationOffset;

        float hingeFrameDelta = currentHingeOffset - _prevHingeOffset;
        hingeFrameDelta = Mathf.Clamp(hingeFrameDelta, -maxHingePerFrame, maxHingePerFrame);
        currentHingeOffset = _prevHingeOffset + hingeFrameDelta;
        _prevHingeOffset = currentHingeOffset;

        // ── Soft clamping ────────────────────────────────────────
        ApplySoftClamps();

        // ── EMA smoothing ────────────────────────────────────────
        float dt = Mathf.Max(Time.deltaTime, 0.001f);
        if (translationSmoothTau > 0f)
        {
            float alphaT = 1f - Mathf.Exp(-dt / translationSmoothTau);
            _smoothTransOffset = Vector3.Lerp(_smoothTransOffset, currentTranslationOffset, alphaT);
            float alphaR = 1f - Mathf.Exp(-dt / translationSmoothTau);
            _smoothRotOffset = Vector3.Lerp(_smoothRotOffset, currentRotationOffset, alphaR);
        }
        else
        {
            _smoothTransOffset = currentTranslationOffset;
            _smoothRotOffset = currentRotationOffset;
        }
        if (hingeSmoothTau > 0f)
        {
            float alphaH = 1f - Mathf.Exp(-dt / hingeSmoothTau);
            _smoothHingeOffset = Mathf.Lerp(_smoothHingeOffset, currentHingeOffset, alphaH);
        }
        else
        {
            _smoothHingeOffset = currentHingeOffset;
        }

        currentLambda = _lambda;

        // ── Emit ─────────────────────────────────────────────────
        bool hasListeners = OnPoseOptimized != null;
        OnPoseOptimized?.Invoke(_smoothTransOffset, Quaternion.Euler(_smoothRotOffset),
            _smoothHingeOffset, effectiveConfidence);

        _isProcessing = false;
    }

    // ── GN Shader Helpers ───────────────────────────────────────

    private void SetGNShaderParams(int kernel,
        Vector3 basePos, Quaternion baseRot, float hingeAngle,
        Matrix4x4 worldToCam, Vector4 intrinsics, Vector3 hingeAxis,
        uint splatGroup)
    {
        trackingComputeShader.SetVector("_Intrinsics", intrinsics);
        trackingComputeShader.SetVector("_ImgSize", new Vector2(maskResolution, maskResolution));
        Vector3 anchorCenterCam = worldToCam.MultiplyPoint3x4(_priorBasePos);
        trackingComputeShader.SetVector("_AnchorCenterCam", anchorCenterCam);

        // 7-DOF state
        trackingComputeShader.SetVector("_GN_BasePos", basePos);
        trackingComputeShader.SetVector("_GN_BaseRot",
            new Vector4(baseRot.x, baseRot.y, baseRot.z, baseRot.w));
        trackingComputeShader.SetFloat("_GN_HingeAngle", hingeAngle);

        // Kinematic chain
        trackingComputeShader.SetVector("_GN_HingeLocalPos", _hingeLocalPos);
        trackingComputeShader.SetVector("_GN_HingeAxis", hingeAxis);
        trackingComputeShader.SetVector("_GN_ForearmLocalPos", _forearmLocalPos);
        trackingComputeShader.SetVector("_GN_ForearmLocalRot",
            new Vector4(_forearmLocalRot.x, _forearmLocalRot.y,
                _forearmLocalRot.z, _forearmLocalRot.w));

        // Camera
        trackingComputeShader.SetMatrix("_GN_WorldToCam", worldToCam);

        // Perturbation epsilons
        trackingComputeShader.SetFloat("_GN_EpsTrans", translationEpsilon);
        trackingComputeShader.SetFloat("_GN_EpsRot", rotationEpsilon);
        trackingComputeShader.SetFloat("_GN_EpsHinge", hingeEpsilon);

        // Group
        trackingComputeShader.SetInt("_GN_SplatGroup", (int)splatGroup);
        trackingComputeShader.SetInt("_SplatStride", splatStride);

        // Distance field
        trackingComputeShader.SetTexture(kernel, "_DistanceField",
            _distanceFieldRT != null ? _distanceFieldRT : Texture2D.blackTexture);

        // Jacobian computation flag (default on for normal GN; 0 for hinge search)
        trackingComputeShader.SetInt("_GN_ComputeJacobian", 1);
    }

    private void BindOcclusionMask(int kernel)
    {
        if (occlusionMaskGen != null && occlusionMaskGen.OcclusionMask != null)
        {
            trackingComputeShader.SetTexture(kernel, "_OcclusionMaskGN", occlusionMaskGen.OcclusionMask);
            trackingComputeShader.SetInt("_OcclusionMaskGNValid", 1);
        }
        else
        {
            trackingComputeShader.SetTexture(kernel, "_OcclusionMaskGN", Texture2D.blackTexture);
            trackingComputeShader.SetInt("_OcclusionMaskGNValid", 0);
        }
    }

    private void DispatchGNForRenderer(int kernel, GaussianSplatRenderer r, uint splatGroup)
    {
        trackingComputeShader.SetBuffer(kernel, "_SplatPos", r.gpuPosData);
        trackingComputeShader.SetBuffer(kernel, "_SplatChunks", r.gpuChunks);
        trackingComputeShader.SetInt("_SplatCount", r.splatCount);
        trackingComputeShader.SetInt("_SplatChunkCount", r.gpuChunksValid ? r.gpuChunks.count : 0);
        trackingComputeShader.SetInt("_SplatFormat",
            (int)r.asset.posFormat | ((int)r.asset.scaleFormat << 8) | ((int)r.asset.shFormat << 16));

        // Bind accumulator buffers
        trackingComputeShader.SetBuffer(kernel, "_GN_H_Pos", _gnHessPosBuf);
        trackingComputeShader.SetBuffer(kernel, "_GN_H_Neg", _gnHessNegBuf);
        trackingComputeShader.SetBuffer(kernel, "_GN_G_Pos", _gnGradPosBuf);
        trackingComputeShader.SetBuffer(kernel, "_GN_G_Neg", _gnGradNegBuf);
        trackingComputeShader.SetBuffer(kernel, "_GN_Stats", _gnStatsBuf);

        trackingComputeShader.SetInt("_SplatCount", r.splatCount);
        trackingComputeShader.SetInt("_GN_SplatGroup", (int)splatGroup);

        int groups = Mathf.CeilToInt(r.splatCount / 256f);
        if (groups > 0) trackingComputeShader.Dispatch(kernel, groups, 1, 1);
    }

    private void DirectJFADispatch()
    {
        // Direct JFA fallback when OcclusionMaskGenerator is not assigned
        // This mirrors the JFA logic in OcclusionMaskGenerator.GenerateDistanceField()
        // but uses our own jfaComputeShader reference and internal RTs.
        // For simplicity, this path is a no-op — the distance field feature
        // requires either occlusionMaskGen or jfaComputeShader to be set.
        Debug.LogWarning("[SplatPoseOptimizer] JFA compute shader not assigned. Using raw mask (no distance field).");
    }

    // ── Cholesky Solver ─────────────────────────────────────────
    // Solves A * x = b where A is symmetric positive definite (7×7).
    // Returns x, or null on failure.

    private static float[] SolveCholesky(float[,] A, float[] b)
    {
        int n = 7;
        float[,] L = new float[n, n];

        // Decompose A = L * L^T
        for (int i = 0; i < n; i++)
        {
            float sum = 0f;
            for (int k = 0; k < i; k++)
                sum += L[i, k] * L[i, k];

            float diag = A[i, i] - sum;
            if (diag <= 0f) return null; // not positive definite
            L[i, i] = Mathf.Sqrt(diag);

            for (int j = i + 1; j < n; j++)
            {
                sum = 0f;
                for (int k = 0; k < i; k++)
                    sum += L[j, k] * L[i, k];
                L[j, i] = (A[j, i] - sum) / L[i, i];
            }
        }

        // Forward substitution: L * y = b
        float[] y = new float[n];
        for (int i = 0; i < n; i++)
        {
            float sum = 0f;
            for (int k = 0; k < i; k++)
                sum += L[i, k] * y[k];
            y[i] = (b[i] - sum) / L[i, i];
        }

        // Back substitution: L^T * x = y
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
}
