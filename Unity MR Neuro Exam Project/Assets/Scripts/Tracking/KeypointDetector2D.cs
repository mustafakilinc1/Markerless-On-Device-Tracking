using System;
using UnityEngine;
using Unity.Collections;
using UnityEngine.Rendering;



/// <summary>
/// Markerless 2D keypoint detector for the 3DGS tracking pipeline.
///
/// Detection modes (tried in order):
///   1. Sentis CNN inference  – primary, GPU-accelerated heatmap net
///   2. Bootstrap edge-snap    – zero-training fallback: project prior + refine via local edge gradient
///   3. Editor-sim stub        – synthetic detections for solver validation without headset
///
/// Occlusion gating samples the OcclusionMaskGenerator to drop keypoints
/// occluded by hands or tools. Prior-guided crop reduces Sentis input size
/// and false positives by centering on the EKF-predicted pose projection.
///
/// Phase 2D — render-and-compare bootstrap + occlusion gating + editor-sim.
/// </summary>
public class KeypointDetector2D : MonoBehaviour
{
    public event Action<KeypointDetectionResult> OnKeypointsDetected;

    // ── Sentis ──────────────────────────────────────────────────

    [Header("Sentis")]
    [SerializeField] private Unity.InferenceEngine.ModelAsset modelAsset;
    [Tooltip("GPU preprocessing shader (crop+resize+normalize). Assigned via Inspector to prevent stripping on device.")]
    [SerializeField] private Shader preprocessShader;
    [Tooltip("Flip the V axis during GPU preprocessing so that shader sampling (bottom-left RT) matches Unity top-left coordinate convention.\nToggle on-device if detections appear vertically inverted.")]
    [SerializeField] private bool flipPreprocessV = true;
    [Tooltip("Enable per-frame contour SDF generation (ReadPixels + CPU Sobel + JFA). Currently contour term is inactive (GPU NE=noShader).")]
    [SerializeField] private bool enableContourSDF = false;
    [Tooltip("Normalization mean (RGB) subtracted from pixels before inference.")]
    [SerializeField] private Vector3 normalizationMean = new Vector3(0.45f, 0.45f, 0.45f);
    [SerializeField] private Vector3 normalizationStd  = new Vector3(0.22f, 0.22f, 0.22f);
    [SerializeField] private int modelInputSize  = 128;
    [SerializeField] private int heatmapSize     = 64;
    [Tooltip("Minimum average confidence across keypoints before falling back to bootstrap.")]
    [Range(0f, 1f)] [SerializeField] private float sentisMinConfidence = 0.3f;

    // ── 3D Keypoint Definitions (used by bootstrap + editor-sim) ─

    [Header("3D Keypoint Definitions")]
    [Tooltip("Keypoints in the robot base's local space (anchor-aligned).")]
    [SerializeField] private DetectorKeypoint3D[] keypoints3D;

    // ── Bootstrap (Edge-Snap Fallback) ──────────────────────────

    [Header("Bootstrap (Edge-Snap Fallback)")]
    [Tooltip("Enable zero-training bootstrap when Sentis confidence is low or model is missing.")]
    [SerializeField] private bool enableBootstrap = true;
    [Tooltip("Search radius (pixels) around the projected prior for edge refinement. " +
             "Reduced from 32 to prevent edge-snap latching onto far-away background edges.")]
    [Range(2, 64)] [SerializeField] private int bootstrapSearchRadius = 16;

    [Tooltip("Multiplier applied to edge gradient strength before confidence clamping. " +
             "Increase for dark/low-contrast scenes where Sobel returns weak gradients. " +
             "Increased 6→10 to counter forearm keypoints at c=0.02–0.10 in typical indoor lighting.")]
    [Range(1f, 12f)] [SerializeField] private float bootstrapEdgeGain = 10f;

    // ── Prior-Guided Crop ───────────────────────────────────────

    [Header("Prior-Guided Crop")]
    [Tooltip("Crop the frame around the projected prior instead of processing the full image.")]
    [SerializeField] private bool usePriorCrop = true;
    [Tooltip("Padding factor applied to the bounding box of projected keypoints.")]
    [Range(1.0f, 3.0f)] [SerializeField] private float cropPaddingFactor = 1.5f;

    // ── Occlusion Gating ────────────────────────────────────────

    [Header("Occlusion Gating")]
    [SerializeField] private OcclusionMaskGenerator occlusionMaskGen;
    [Tooltip("Mask values above this threshold are considered occluded.")]
    [Range(0.1f, 1.0f)] [SerializeField] private float occlusionThreshold = 0.5f;

    // ── Editor Simulation ───────────────────────────────────────

    [Header("Editor Simulation")]
    [Tooltip("Generate synthetic detections from known pose (for solver testing without a net).")]
    [SerializeField] private bool editorSimulateDetections = false;
    [Tooltip("Gaussian noise std (pixels) added to synthetic detections.")]
    [Range(0f, 10f)] [SerializeField] private float editorSimNoisePx = 2.0f;

    // ── Dependencies ────────────────────────────────────────────

    private CameraFrameProvider cameraProvider;
    private SparsePoseSolver    sparsePoseSolver;
    private int _bootstrapDiagFrame;
    private Unity.InferenceEngine.Worker  worker;
    private int  numKeypoints;
    private bool isInitialized;

    // Channel remap: Sentis model outputs 8 channels (Base_TopLeft, Base_TopRight,
    // Base_BottomLeft, Base_BottomRight, Base_CenterRear, Elbow_Pivot, Forearm_Mid,
    // Forearm_TCP).  The 6-keypoint config uses only indices 0-3, 5, 7.
    // Null when model channels == keypoints3D.Length (no remap needed).
    private int[] _sentisChannelMap;

    // Sentis
    private RenderTexture preprocessRT;
    private Material      preprocessMat;
    private bool          _gpuPreprocess;    // true when GPU shader path is available
    private Texture2D     _cpuTexture;       // CPU fallback crop buffer
    private int           _sentisDiagFrame;  // throttled Sentis peak log counter

    // Occlusion
    private int           _occlusionFrameCounter;  // throttle occlusion readback

    // Bootstrap
    private Vector3    _priorWorldPos;
    private Quaternion _priorWorldRot;
    private float      _priorHingeAngle;
    private bool       _priorsValid;

    // SDF cache (used for richer edge refinement when available)
    private NativeArray<float> _cachedSDF;
    private bool               _sdfCacheValid;
    private AsyncGPUReadbackRequest _sdfReadbackPending;

    // WI-4c: Contour SDF pipeline — generates edge mask + JFA distance field per frame
    private RenderTexture _contourEdgeMaskRT;
    private Texture2D     _contourDownsampleTex;
    private bool          _contourSdfAvailable;

    // Output
    private KeypointDetectionResult lastResult;

    // ── Public API ──────────────────────────────────────────────

    public bool IsRunning { get; private set; }
    public KeypointDetectionResult LastResult => lastResult;
    public int  NumKeypoints => numKeypoints;
    public bool HasSentisModel => modelAsset != null;
    public bool BootstrapEnabled => enableBootstrap;
    public bool PriorsValid => _priorsValid;

    /// <summary>
    /// Feed the EKF-predicted pose for the upcoming frame.
    /// Called by KalmanPoseFusion every LateUpdate before the next Update's camera frame.
    /// </summary>
    public void SetPriorPose(Vector3 worldPos, Quaternion worldRot, float hingeAngle)
    {
        _priorWorldPos   = worldPos;
        _priorWorldRot   = worldRot;
        _priorHingeAngle = hingeAngle;
        _priorsValid     = true;
    }

    /// <summary>
    /// Returns the 2D pixel projection of a keypoint given the current priors and intrinsics.
    /// Returns Vector2.negativeInfinity if behind the camera.
    /// </summary>
    public Vector2 ProjectKeypoint(DetectorKeypoint3D kp, CameraIntrinsics intrinsics)
    {
        if (!_priorsValid || cameraProvider == null) return Vector2.negativeInfinity;
        return ProjectKeypoint(kp, intrinsics, cameraProvider.GetCameraToWorldMatrix());
    }

    /// <summary>
    /// Projects a keypoint using the full camera pose (not head pose approximation).
    /// </summary>
    public Vector2 ProjectKeypoint(DetectorKeypoint3D kp, CameraIntrinsics intrinsics, Matrix4x4 cameraToWorld)
    {
        if (!_priorsValid) return Vector2.negativeInfinity;

        Vector3 hingePivot = sparsePoseSolver != null ? sparsePoseSolver.HingeLocalPivot : Vector3.zero;
        Vector3 hingeAxis  = sparsePoseSolver != null ? sparsePoseSolver.HingeLocalAxis  : Vector3.right;
        Vector3 baseScale  = sparsePoseSolver != null ? sparsePoseSolver.PhysicalKeypointScale : Vector3.one;

        Vector3 worldPos = KeypointGeometry.ToWorld(
            kp, _priorWorldPos, _priorWorldRot, _priorHingeAngle, hingePivot, hingeAxis, baseScale);

        Vector3 P_cam = cameraToWorld.inverse.MultiplyPoint3x4(worldPos);
        if (P_cam.z <= 0.001f) return Vector2.negativeInfinity;

        float u = (P_cam.x / P_cam.z) * intrinsics.fx + intrinsics.cx;
        float v = intrinsics.height - ((P_cam.y / P_cam.z) * intrinsics.fy + intrinsics.cy);
        return new Vector2(u, v);
    }

    // ── Lifecycle ───────────────────────────────────────────────

    private void Start()
    {
        cameraProvider = GetComponentInParent<CameraFrameProvider>();
        if (cameraProvider == null)
            cameraProvider = FindFirstObjectByType<CameraFrameProvider>();

        if (cameraProvider == null)
        {
            Debug.LogError("[KeypointDetector2D] No CameraFrameProvider found.");
            return;
        }

        if (occlusionMaskGen == null)
            occlusionMaskGen = FindFirstObjectByType<OcclusionMaskGenerator>();

        sparsePoseSolver = FindFirstObjectByType<SparsePoseSolver>();

        // Eagerly populate 3D keypoints so ComputeCropRegion() always returns a valid
        // prior-guided crop.  Previously lazy-initialized only inside BootstrapDetect,
        // which never ran because the false 1.00 peak confidence blocked the fallback.
        if (keypoints3D == null || keypoints3D.Length == 0)
            keypoints3D = GenerateDefaultKeypoints();

        // The ONNX model is trained at 512×512 input → 128×128 heatmap.
        // Scene overrides may serialize old values — validate against expected sizes.
        if (modelInputSize != 512)
        {
            Debug.LogWarning($"[KeypointDetector2D] modelInputSize override {modelInputSize}→512 (ONNX model is 512×512).");
            modelInputSize = 512;
            heatmapSize    = 128;
        }

        // Sentis 2.2.0 supports Quest 3 / Android IL2CPP via GPUCompute backend.
        // All ops in this model (Conv, Relu, MaxPool, ConvTranspose, Concat) are standard.
        bool hasSentis = modelAsset != null;
        if (hasSentis) InitializeModel();

        // Detector runs first so bootstrap can gate Sentis failures
        cameraProvider.OnNewFrame += OnNewCameraFrame;
        IsRunning = true;

        string mode = hasSentis ? "Sentis" : "Bootstrap";
        if (enableBootstrap && hasSentis) mode = "Sentis + Bootstrap fallback";
        Debug.Log($"[KeypointDetector2D] Ready ({numKeypoints} keypoints, mode={mode}).");
    }

    private void OnDestroy()
    {
        if (cameraProvider != null)
            cameraProvider.OnNewFrame -= OnNewCameraFrame;
        worker?.Dispose();
        if (preprocessRT   != null) { preprocessRT.Release(); Destroy(preprocessRT); }
        if (preprocessMat  != null) Destroy(preprocessMat);
        if (_cpuTexture    != null) Destroy(_cpuTexture);
        if (_cachedSDF.IsCreated) _cachedSDF.Dispose();
        if (_contourEdgeMaskRT != null) { _contourEdgeMaskRT.Release(); Destroy(_contourEdgeMaskRT); }
        if (_contourDownsampleTex != null) Destroy(_contourDownsampleTex);
    }

    // ── Sentis Initialization ───────────────────────────────────

    private void InitializeModel()
    {
        try
        {
            Unity.InferenceEngine.Model model = Unity.InferenceEngine.ModelLoader.Load(modelAsset);
            // Auto-detect input/output from ONNX metadata: input=("image",1,3,128,128), output=("heatmaps",1,8,64,64)
            worker = new Unity.InferenceEngine.Worker(model, Unity.InferenceEngine.BackendType.GPUCompute);

            // Warm-up inference to determine output shape
            using (var dummyInput = new Unity.InferenceEngine.Tensor<float>(new Unity.InferenceEngine.TensorShape(1, 3, modelInputSize, modelInputSize), new float[3 * modelInputSize * modelInputSize]))
            {
                worker.Schedule(dummyInput);
                var output = worker.PeekOutput() as Unity.InferenceEngine.Tensor<float>;
                if (output != null)
                {
                    var outShape = output.shape;
                    int modelChannels = outShape[1];
                    heatmapSize   = outShape[2];

                    // Model is natively 6 channels (solver keypoints in order:
                    // 0=base_ctl, 1=base_ctr, 2=base_cbl, 3=base_cbr,
                    // 4=elbow_pivot, 5=forearm_end). No remap needed.
                    numKeypoints  = modelChannels;
                    _sentisChannelMap = null;

                    // Verify channel alignment with keypoints3D (populated in Start)
                    if (keypoints3D != null && keypoints3D.Length > 0 && modelChannels != keypoints3D.Length)
                    {
                        Debug.LogWarning($"[KeypointDetector2D] Model outputs {modelChannels} channels but {keypoints3D.Length} keypoints defined. Channel remap may be needed.");
                    }

                    Debug.Log($"[KeypointDetector2D] Sentis warm-up: outShape=({outShape[0]},{outShape[1]},{outShape[2]},{outShape[3]}), numKeypoints={numKeypoints}, heatmapSize={heatmapSize}, keypoints3D={keypoints3D?.Length ?? 0}");
                }
                else
                {
                    Debug.LogError("[KeypointDetector2D] Failed to retrieve output shape from warm-up.");
                }
            }

            // ARGBHalf: enough range for negative normalized pixel values
            preprocessRT = new RenderTexture(modelInputSize, modelInputSize, 0, RenderTextureFormat.ARGBHalf);
            preprocessRT.Create();

            // Resolve preprocess shader: prefer the Inspector-assigned reference
            // (which survives build stripping), then fall back to Shader.Find.
            Shader shader = preprocessShader;
            if (shader == null)
                shader = Shader.Find("Hidden/KeypointPreprocess");
            if (shader != null)
            {
                preprocessMat = new Material(shader);
                _gpuPreprocess = true;
                Debug.Log($"[KeypointDetector2D] GPU preprocessing enabled (shader={shader.name}).");
            }
            else
            {
                _gpuPreprocess = false;
                Debug.LogWarning("[KeypointDetector2D] Hidden/KeypointPreprocess shader not found — Sentis will use CPU fallback preprocessing.");
            }

            isInitialized = true;
            Debug.Log($"[KeypointDetector2D] Sentis model loaded successfully (GPUCompute backend, {numKeypoints} keypoints, gpuPreprocess={_gpuPreprocess}).");
        }
        catch (Exception ex)
        {
            Debug.LogError($"[KeypointDetector2D] Sentis init failed: {ex.Message}. Bootstrap will be used.");
            modelAsset = null;
            worker?.Dispose();
            worker = null;
        }
    }

    /// <summary>
    /// Ensures preprocessRT is the correct size and format (ARGBHalf for negative normalized values).
    /// </summary>
    private void RecreatePreprocessRT()
    {
        if (preprocessRT != null && preprocessRT.width == modelInputSize && preprocessRT.height == modelInputSize)
            return;
        if (preprocessRT != null) { preprocessRT.Release(); Destroy(preprocessRT); }
        preprocessRT = new RenderTexture(modelInputSize, modelInputSize, 0, RenderTextureFormat.ARGBHalf);
        preprocessRT.Create();
    }

    // ── Main Frame Handler ──────────────────────────────────────

    private void OnNewCameraFrame(CameraFrameData frame)
    {
        if (!IsRunning) return;

        // Editor-sim: synthetic detections when no real camera
#if UNITY_EDITOR
        if (editorSimulateDetections)
        {
            var simResult = EditorSimulateDetections(frame);
            if (simResult.Keypoints != null)
            {
                lastResult = simResult;
                ApplyOcclusionGating(ref lastResult, frame);
                OnKeypointsDetected?.Invoke(lastResult);
            }
            return;
        }
#endif

        // Try to pull fresh SDF from the occlusion mask generator
        TryUpdateSDFCache();

        // WI-4c: Generate contour edge distance field so the SparsePoseSolver contour
        // SDF term actually engages.  Without this, contour=(0,0.000) every frame.
        // We down-sample the camera frame to maskResolution, compute a CPU Sobel edge
        // mask, and dispatch JFA to produce a smooth distance field.
        TryGenerateContourSDF(frame);

        KeypointDetectionResult result = default;
        string detectionSource = "None";

        // ── Detection pipeline ──────────────────────────────────
        // 1. Sentis inference (if model available)
        KeypointDetectionResult sentisResult = default;
        float sentisMeanConf = 0f;
        bool sentisPassed = false;
        if (modelAsset != null && isInitialized)
        {
            sentisResult = SentisDetect(frame);
            if (sentisResult.Keypoints != null)
            {
                sentisMeanConf = AverageConf(sentisResult);
                sentisPassed = sentisMeanConf >= sentisMinConfidence;
            }
        }

        // 2. Bootstrap fallback (if Sentis unavailable or low confidence)
        bool sentisFailed = sentisResult.Keypoints == null || !sentisPassed;
        if (sentisFailed && enableBootstrap && _priorsValid)
        {
            var bootstrapResult = BootstrapDetect(frame);
            if (bootstrapResult.Keypoints != null)
            {
                if (sentisResult.Keypoints == null)
                {
                    result = bootstrapResult;
                    detectionSource = "Bootstrap";
                }
                else
                {
                    result = MergeDetections(sentisResult, bootstrapResult);
                    detectionSource = "Merged";
                }
            }
        }

        if (result.Keypoints == null && sentisResult.Keypoints != null)
        {
            result = sentisResult;
            detectionSource = "Sentis";
        }

        // 3. Still nothing — editor-sim stub as last resort in editor
#if UNITY_EDITOR
        if (result.Keypoints == null && _priorsValid)
        {
            result = EditorSimulateDetections(frame);
            detectionSource = "EditorSim";
        }
#endif

        if (result.Keypoints == null) return;

        // ── Diagnostics: log detection source + keypoints every ~60 frames ──
        _bootstrapDiagFrame++;
        if (_bootstrapDiagFrame <= 2 || _bootstrapDiagFrame % 60 == 0)
        {
            var sb = new System.Text.StringBuilder();
            sb.Append($"[KeypointDetector2D] #{_bootstrapDiagFrame} source={detectionSource} sentisMeanConf={sentisMeanConf:F2} sentisPassed={sentisPassed}: ");
            for (int i = 0; i < result.Keypoints.Length && i < keypoints3D.Length; i++)
            {
                var kp = result.Keypoints[i];
                sb.Append($"{keypoints3D[i].name}=({kp.x:F0},{kp.y:F0}) c={result.Confidences[i]:F2} ");
            }
            sb.Append($" finalMeanConf={AverageConf(result):F2}");
            Debug.Log(sb.ToString());
        }

        // ── Post-processing ─────────────────────────────────────
        ApplyOcclusionGating(ref result, frame);
        lastResult = result;
        OnKeypointsDetected?.Invoke(lastResult);
    }

    // ── Sentis Detection ────────────────────────────────────────

    private KeypointDetectionResult SentisDetect(CameraFrameData frame)
    {
        float t0 = Time.realtimeSinceStartup;

        try
        {
            RectInt cropRegion = new RectInt(0, 0, frame.Width, frame.Height);
            if (usePriorCrop && _priorsValid)
            {
                cropRegion = ComputeCropRegion(frame);
                cropRegion = ClampToFrame(cropRegion, frame.Width, frame.Height);
            }

            int cropW = cropRegion.width;
            int cropH = cropRegion.height;

            if (_gpuPreprocess && preprocessMat != null)
            {
                // ── GPU Crop + Resize + Normalize (single Blit pass) ──
                float uOff   = (float)cropRegion.x / frame.Width;
                float vOff   = (float)cropRegion.y / frame.Height;
                float uScale = (float)cropW / frame.Width;
                float vScale = (float)cropH / frame.Height;

                preprocessMat.SetVector("_Mean",    normalizationMean);
                preprocessMat.SetVector("_InvStd",  new Vector3(1f/normalizationStd.x, 1f/normalizationStd.y, 1f/normalizationStd.z));
                preprocessMat.SetVector("_CropOffset", new Vector2(uOff, vOff));
                preprocessMat.SetVector("_CropScale",  new Vector2(uScale, vScale));
                preprocessMat.SetFloat("_FlipV", flipPreprocessV ? 1f : 0f);
                // Selects the mip that area-filters the crop→model-input downsample.
                // frame.FrameTexture is CameraFrameProvider's mip-mapped frame RT.
                preprocessMat.SetFloat("_TargetSize", modelInputSize);

                RecreatePreprocessRT();
                Graphics.Blit(frame.FrameTexture, preprocessRT, preprocessMat);

                using var inputTensor  = new Unity.InferenceEngine.Tensor<float>(new Unity.InferenceEngine.TensorShape(1, 3, modelInputSize, modelInputSize));
                Unity.InferenceEngine.TextureConverter.ToTensor(preprocessRT, inputTensor, new Unity.InferenceEngine.TextureTransform());
                worker.Schedule(inputTensor);
            }
            else
            {
                // ── CPU fallback: ReadPixels crop + Blit resize + normalize ──
                RenderTexture.active = frame.FrameTexture;
                if (_cpuTexture == null || _cpuTexture.width != cropW || _cpuTexture.height != cropH)
                {
                    if (_cpuTexture != null) Destroy(_cpuTexture);
                    _cpuTexture = new Texture2D(cropW, cropH, TextureFormat.RGBA32, false, false);
                }
                _cpuTexture.ReadPixels(new Rect(cropRegion.x, cropRegion.y, cropW, cropH), 0, 0);
                _cpuTexture.Apply();
                RenderTexture.active = null;

                // Resize crop to model input size (via GPU Blit, then read back)
                var resizeTemp = RenderTexture.GetTemporary(modelInputSize, modelInputSize, 0, RenderTextureFormat.ARGB32);
                Graphics.Blit(_cpuTexture, resizeTemp);
                RenderTexture.active = resizeTemp;
                var readTex = new Texture2D(modelInputSize, modelInputSize, TextureFormat.RGBA32, false, false);
                readTex.ReadPixels(new Rect(0, 0, modelInputSize, modelInputSize), 0, 0);
                readTex.Apply();
                RenderTexture.active = null;
                RenderTexture.ReleaseTemporary(resizeTemp);

                Color32[] pixels = readTex.GetPixels32();
                Destroy(readTex);

                int npixels = modelInputSize * modelInputSize;
                float[] normData = new float[3 * npixels];
                float mr = normalizationMean.x, mg = normalizationMean.y, mb = normalizationMean.z;
                float sr = normalizationStd.x,  sg = normalizationStd.y,  sb = normalizationStd.z;

                for (int i = 0; i < npixels; i++)
                {
                    Color32 c = pixels[i];
                    normData[0 * npixels + i] = (c.r / 255f - mr) / sr;
                    normData[1 * npixels + i] = (c.g / 255f - mg) / sg;
                    normData[2 * npixels + i] = (c.b / 255f - mb) / sb;
                }

                using var inputTensor = new Unity.InferenceEngine.Tensor<float>(new Unity.InferenceEngine.TensorShape(1, 3, modelInputSize, modelInputSize), normData);
                worker.Schedule(inputTensor);
            }

            using var outputTensor = worker.PeekOutput() as Unity.InferenceEngine.Tensor<float>;
            if (outputTensor == null)
                throw new InvalidOperationException("[KeypointDetector2D] Sentis PeekOutput returned null — inference failed.");

            // Readback GPU tensor to CPU (6×128×128 ≈ 98k floats)
            var cpuTensor = outputTensor.ReadbackAndClone();
            float[] heatmapData = new float[cpuTensor.shape.length];
            for (int i = 0; i < heatmapData.Length; i++) heatmapData[i] = cpuTensor[i];
            cpuTensor.Dispose();

            var keypoints   = new Vector2[numKeypoints];
            var confidences = new float[numKeypoints];
            int hmPerChannel = heatmapSize * heatmapSize;

            for (int k = 0; k < numKeypoints; k++)
            {
                int srcChannel = _sentisChannelMap != null ? _sentisChannelMap[k] : k;

                // ── 1. Find argmax (peak location + value) ────────
                float peakVal  = -1e12f;
                int   peakX    = 0;
                int   peakY    = 0;
                int   baseIdx  = srcChannel * hmPerChannel;
                for (int y = 0; y < heatmapSize; y++)
                {
                    int rowStart = baseIdx + y * heatmapSize;
                    for (int x = 0; x < heatmapSize; x++)
                    {
                        float val = heatmapData[rowStart + x];
                        if (val > peakVal) { peakVal = val; peakX = x; peakY = y; }
                    }
                }

                // ── 2. Local 5×5 soft-argmax around the peak ──────
                int winSize = 5;
                int half    = winSize / 2;
                int x0 = Mathf.Max(peakX - half, 0);
                int x1 = Mathf.Min(peakX + half, heatmapSize - 1);
                int y0 = Mathf.Max(peakY - half, 0);
                int y1 = Mathf.Min(peakY + half, heatmapSize - 1);

                // Find window minimum to threshold out uniform background
                float winMin = float.MaxValue;
                for (int y = y0; y <= y1; y++)
                {
                    int rowStart = baseIdx + y * heatmapSize;
                    for (int x = x0; x <= x1; x++)
                    {
                        float v = heatmapData[rowStart + x];
                        if (v < winMin) winMin = v;
                    }
                }

                float wSum = 0f, wSumX = 0f, wSumY = 0f;
                for (int y = y0; y <= y1; y++)
                {
                    int rowStart = baseIdx + y * heatmapSize;
                    for (int x = x0; x <= x1; x++)
                    {
                        float w = Mathf.Max(heatmapData[rowStart + x] - winMin, 0f);
                        wSum  += w;
                        wSumX += w * x;
                        wSumY += w * y;
                    }
                }

                float cx = (wSum > 1e-6f) ? (wSumX / wSum) : (peakX);
                float cy = (wSum > 1e-6f) ? (wSumY / wSum) : (peakY);

                // Map from heatmap coords → crop coords → full-frame coords
                float cropU = cx / heatmapSize * cropW + cropRegion.x;
                float cropV = cy / heatmapSize * cropH + cropRegion.y;

                keypoints[k]   = new Vector2(cropU, cropV);
                confidences[k] = Mathf.Clamp01(peakVal);
            }

            // ── Sentis peak diagnostic (throttled) ──────────────
            _sentisDiagFrame++;
            if (_sentisDiagFrame <= 2 || _sentisDiagFrame % 60 == 0)
            {
                // Use channel 0 (base_ctl) raw peak for orientation verification
                float rawPeakVal = confidences[0];
                float rawPeakU  = keypoints[0].x;
                float rawPeakV  = keypoints[0].y;
                Debug.Log($"[KeypointDetector2D] Sentis#{_sentisDiagFrame} ch0-peak: " +
                    $"val={rawPeakVal:F4} pixel=({rawPeakU:F1},{rawPeakV:F1}) " +
                    $"crop=({cropRegion.x},{cropRegion.y} {cropW}x{cropH}) " +
                    $"frame={frame.Width}x{frame.Height} flipV={flipPreprocessV}");
            }

            // ── Center-collapse rejection guard ─────────────────
            // When a heatmap channel produces only uniform noise, the peak falls near
            // the image center and carries a very low value.  Zeroing confidence for
            // such detections prevents the SparsePoseSolver from chasing phantom
            // center-collapsed keypoints.
            float cropCx = cropRegion.x + cropW * 0.5f;
            float cropCy = cropRegion.y + cropH * 0.5f;
            const float centerProximityPx = 10f;
            const float minPeakFloor      = 0.05f;
            for (int k = 0; k < numKeypoints; k++)
            {
                float dx = keypoints[k].x - cropCx;
                float dy = keypoints[k].y - cropCy;
                float distFromCenter = Mathf.Sqrt(dx * dx + dy * dy);
                if (distFromCenter < centerProximityPx && confidences[k] < minPeakFloor)
                    confidences[k] = 0f;
            }

            return new KeypointDetectionResult
            {
                Keypoints       = keypoints,
                Confidences     = confidences,
                Timestamp       = frame.Timestamp,
                Intrinsics      = frame.Intrinsics,
                InferenceTimeMs = (Time.realtimeSinceStartup - t0) * 1000f,
                CameraToWorld   = frame.CameraToWorld,
            };
        }
        catch (Exception ex)
        {
            Debug.LogWarning($"[KeypointDetector2D] Sentis inference failed: {ex.Message}");
            return default;
        }
    }

    // ── Bootstrap Detection (Edge-Snap Fallback) ────────────────

    /// <summary>
    /// Zero-training fallback: projects the 3D keypoints using the prior pose,
    /// then refines each by searching for the strongest local edge.
    /// </summary>
    private KeypointDetectionResult BootstrapDetect(CameraFrameData frame)
    {
        if (keypoints3D == null || keypoints3D.Length == 0)
        {
            // Auto-generate keypoints from transform hierarchy
            keypoints3D = GenerateDefaultKeypoints();
        }
        if (keypoints3D == null || keypoints3D.Length == 0)
            return default;

        float t0 = Time.realtimeSinceStartup;
        int n    = keypoints3D.Length;
        var kps  = new Vector2[n];
        var conf = new float[n];
        int searchRadius = bootstrapSearchRadius;
        int windowSize   = searchRadius * 2 + 1;

        // ── Precompute camera proj params once for all keypoints ─
        Quaternion camRotInv = Quaternion.Inverse(frame.CameraToWorld.rotation);
        Vector3    camPos    = frame.CameraToWorld.GetPosition();
        Vector3    hingePivot = sparsePoseSolver != null ? sparsePoseSolver.HingeLocalPivot : Vector3.zero;
        Vector3    hingeAxis  = sparsePoseSolver != null ? sparsePoseSolver.HingeLocalAxis  : Vector3.right;
        Vector3    baseScale  = sparsePoseSolver != null ? sparsePoseSolver.PhysicalKeypointScale : Vector3.one;

        // ── Crop region (same as SentisDetect prior crop) ────────
        RectInt cropRegion = new RectInt(0, 0, frame.Width, frame.Height);
        if (usePriorCrop && _priorsValid)
        {
            cropRegion = ComputeCropRegion(frame);
            cropRegion = ClampToFrame(cropRegion, frame.Width, frame.Height);
        }

        // Read only the crop region from GPU (not the full frame)
        int cropW = cropRegion.width;
        int cropH = cropRegion.height;
        RenderTexture.active = frame.FrameTexture;
        var cropReadTex = new Texture2D(cropW, cropH, TextureFormat.RGBA32, false, false);
        cropReadTex.ReadPixels(new Rect(cropRegion.x, cropRegion.y, cropW, cropH), 0, 0);
        cropReadTex.Apply();
        var fullFramePixels = cropReadTex.GetPixels32();
        Destroy(cropReadTex);
        RenderTexture.active = null;

        CameraIntrinsics intrin = frame.Intrinsics;
        float edgeGain = bootstrapEdgeGain;

        for (int k = 0; k < n; k++)
        {
            var kp3D = keypoints3D[k];

            // Project 3D→2D using prior pose + hinge (matches SparsePoseSolver)
            Vector3 worldPos = KeypointGeometry.ToWorld(
                kp3D, _priorWorldPos, _priorWorldRot, _priorHingeAngle, hingePivot, hingeAxis, baseScale);
            Vector3 P_cam = camRotInv * (worldPos - camPos);
            if (P_cam.z <= 0.001f)
            {
                kps[k]  = Vector2.negativeInfinity;
                conf[k] = 0f;
                continue;
            }
            float u = (P_cam.x / P_cam.z) * intrin.fx + intrin.cx;
            float v = intrin.height - ((P_cam.y / P_cam.z) * intrin.fy + intrin.cy);
            Vector2 projUV = new Vector2(u, v);

            // Offset to crop-local coordinates
            float localU = u - cropRegion.x;
            float localV = v - cropRegion.y;
            if (localU < 0 || localU >= cropW ||
                localV < 0 || localV >= cropH)
            {
                kps[k]   = projUV;
                conf[k]  = 0f;
                continue;
            }

            int cx = Mathf.RoundToInt(localU);
            int cy = Mathf.RoundToInt(localV);

            // Search window around the projection (clamped to crop bounds)
            int x0 = Mathf.Max(cx - searchRadius, 0);
            int x1 = Mathf.Min(cx + searchRadius, cropW - 1);
            int y0 = Mathf.Max(cy - searchRadius, 0);
            int y1 = Mathf.Min(cy + searchRadius, cropH - 1);

            float bestScore = -1f;
            int   bestX     = cx;
            int   bestY     = cy;
            float bestEdge  = 0f;

            // WI-4b: Distance-weighted edge search.  Pure edge-strength favours far-away
            // background edges (carpet, bookshelf) over the real arm feature near the
            // projection.  Multiply edge by a Gaussian distance falloff so nearby edges
            // are preferred — the arm surface edge at the projected point is the correct answer.
            float distSigma = searchRadius * 0.4f; // 1σ ≈ 40% of search radius (~6.4 px for r=16)

            for (int y = y0; y <= y1; y++)
            {
                for (int x = x0; x <= x1; x++)
                {
                    float edge = ComputeEdgeStrength(fullFramePixels, cropW, cropH, x, y);
                    float dx = x - cx;
                    float dy = y - cy;
                    float distSq = dx * dx + dy * dy;
                    float distWeight = Mathf.Exp(-distSq / (2f * distSigma * distSigma));
                    float score = edge * distWeight;

                    if (score > bestScore)
                    {
                        bestScore = score;
                        bestX     = x;
                        bestY     = y;
                        bestEdge  = edge;
                    }
                }
            }

            kps[k]  = new Vector2(bestX + cropRegion.x, bestY + cropRegion.y);
            // WI-4b: Confidence reflects match quality — edge strength scaled by distance weight
            // (not just raw edge — a strong edge far away is a false positive, not a good detection).
            float distAtBest = Mathf.Sqrt((bestX - cx) * (bestX - cx) + (bestY - cy) * (bestY - cy));
            float distConfWeight = Mathf.Exp(-distAtBest / distSigma);
            conf[k] = Mathf.Clamp01(bestEdge * distConfWeight * edgeGain);
        }

        // WI-4a: Count valid keypoints.  If more than half are OOB / behind-camera,
        // return default so the solver holds prior instead of solving on noise.
        int fw = frame.Width;
        int fh = frame.Height;
        int validCount = 0;
        for (int k = 0; k < n; k++)
        {
            if (!float.IsNegativeInfinity(kps[k].x) &&
                kps[k].x >= 0 && kps[k].x < fw &&
                kps[k].y >= 0 && kps[k].y < fh)
                validCount++;
        }
        if (validCount < n / 2)
        {
            return default;
        }

        return new KeypointDetectionResult
        {
            Keypoints       = kps,
            Confidences     = conf,
            Timestamp       = frame.Timestamp,
            Intrinsics      = frame.Intrinsics,
            InferenceTimeMs = (Time.realtimeSinceStartup - t0) * 1000f,
            CameraToWorld   = frame.CameraToWorld,
        };
    }

    /// <summary>
    /// Simple Sobel-based edge strength at a pixel (luminance gradient magnitude).
    /// </summary>
    private static float ComputeEdgeStrength(Color32[] pixels, int w, int h, int x, int y)
    {
        float L(int px, int py)
        {
            int idx = Mathf.Clamp(py, 0, h - 1) * w + Mathf.Clamp(px, 0, w - 1);
            Color32 c = pixels[idx];
            return 0.299f * c.r + 0.587f * c.g + 0.114f * c.b;
        }

        float gx = -1f * L(x - 1, y - 1) + 1f * L(x + 1, y - 1)
                 + -2f * L(x - 1, y)     + 2f * L(x + 1, y)
                 + -1f * L(x - 1, y + 1) + 1f * L(x + 1, y + 1);

        float gy = -1f * L(x - 1, y - 1) - 2f * L(x, y - 1) - 1f * L(x + 1, y - 1)
                 +  1f * L(x - 1, y + 1) + 2f * L(x, y + 1) + 1f * L(x + 1, y + 1);

        return Mathf.Sqrt(gx * gx + gy * gy) / (255f * 4f); // normalize to [0, ~1]
    }

    /// <summary>
    /// Auto-generates keypoint 3D definitions from the scene hierarchy when none are configured.
    /// Uses the SplatPoseOptimizer's calculated hinge/forearm offsets.
    /// </summary>
    private DetectorKeypoint3D[] GenerateDefaultKeypoints()
    {
        // Phase 1: try SparsePoseSolver's keypoints (authoritative 3D definitions)
        var sparseSolver = FindFirstObjectByType<SparsePoseSolver>();
        if (sparseSolver != null)
        {
            var skp = sparseSolver.GetKeypoints();
            if (skp != null && skp.Length > 0)
            {
                Debug.Log($"[KeypointDetector2D] Using {skp.Length} keypoints from SparsePoseSolver.");
                return skp;
            }
        }

        // Phase 2: fallback — generate from 3DGS scene hierarchy
        var optimiser = FindFirstObjectByType<SplatPoseOptimizer>();
        if (optimiser == null || optimiser.baseTransform == null)
        {
            Debug.LogWarning("[KeypointDetector2D] No keypoints3D configured and no SplatPoseOptimizer found. Bootstrap cannot run.");
            return null;
        }

        Transform baseT = optimiser.baseTransform;
        var list = new System.Collections.Generic.List<DetectorKeypoint3D>();

        // Base reference points: corners of a bounding box approximated from the base renderer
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

            list.Add(new DetectorKeypoint3D { name = "base_ctl", localPosition = c + new Vector3(-extBase.x, -extBase.y, 0), minConfidence = 0.3f });
            list.Add(new DetectorKeypoint3D { name = "base_ctr", localPosition = c + new Vector3( extBase.x, -extBase.y, 0), minConfidence = 0.3f });
            list.Add(new DetectorKeypoint3D { name = "base_cbl", localPosition = c + new Vector3(-extBase.x,  extBase.y, 0), minConfidence = 0.3f });
            list.Add(new DetectorKeypoint3D { name = "base_cbr", localPosition = c + new Vector3( extBase.x,  extBase.y, 0), minConfidence = 0.3f });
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

        Debug.Log($"[KeypointDetector2D] Auto-generated {list.Count} default keypoints from scene hierarchy.");
        return list.Count > 0 ? list.ToArray() : null;
    }

    // ── Prior-Guided Crop ───────────────────────────────────────

    /// <summary>
    /// Computes a crop region centered on the projected prior pose,
    /// sized to encompass all projected keypoints with padding.
    /// </summary>
    private RectInt ComputeCropRegion(CameraFrameData frame)
    {
        if (keypoints3D == null || keypoints3D.Length == 0)
            return new RectInt(0, 0, frame.Width, frame.Height);

        Vector2 minUV = Vector2.one * float.MaxValue;
        Vector2 maxUV = Vector2.one * float.MinValue;

        foreach (var kp in keypoints3D)
        {
            Vector2 uv = ProjectKeypoint(kp, frame.Intrinsics, frame.CameraToWorld);
            if (float.IsNegativeInfinity(uv.x)) continue;
            minUV = Vector2.Min(minUV, uv);
            maxUV = Vector2.Max(maxUV, uv);
        }

        if (minUV.x > maxUV.x) // no valid projections
            return new RectInt(0, 0, frame.Width, frame.Height);

        Vector2 center = (minUV + maxUV) * 0.5f;
        Vector2 halfSize = (maxUV - minUV) * 0.5f * cropPaddingFactor;

        // Ensure minimum size for the model
        float minHalf = modelInputSize * 0.5f;
        halfSize.x = Mathf.Max(halfSize.x, minHalf);
        halfSize.y = Mathf.Max(halfSize.y, minHalf);

        int x = Mathf.RoundToInt(center.x - halfSize.x);
        int y = Mathf.RoundToInt(center.y - halfSize.y);
        int w = Mathf.RoundToInt(halfSize.x * 2f);
        int h = Mathf.RoundToInt(halfSize.y * 2f);

        return new RectInt(x, y, w, h);
    }

    private static RectInt ClampToFrame(RectInt r, int fw, int fh)
    {
        int x = Mathf.Clamp(r.x, 0, fw - 1);
        int y = Mathf.Clamp(r.y, 0, fh - 1);
        int w = Mathf.Min(r.width,  fw - x);
        int h = Mathf.Min(r.height, fh - y);
        return new RectInt(x, y, w, h);
    }

    // ── Occlusion Gating ────────────────────────────────────────

    private void ApplyOcclusionGating(ref KeypointDetectionResult result, CameraFrameData frame)
    {
        if (occlusionMaskGen == null) return;
        if (result.Keypoints == null || result.Keypoints.Length == 0) return;

        // Read occlusion mask into CPU every N frames (the mask updates slowly)
        _occlusionFrameCounter++;
        if (_occlusionFrameCounter % 3 != 0) return; // every 3rd frame (~10 FPS actual)

        // The mask is generated in LateUpdate, so we read the previous frame's mask
        var mask = occlusionMaskGen.OcclusionMask;
        if (mask == null) return;

        int mw = mask.width;
        int mh = mask.height;
        if (mw <= 0 || mh <= 0) return;
        float scaleX = (float)mw / frame.Width;
        float scaleY = (float)mh / frame.Height;

        // Synchronous readback of the small R8 mask
        RenderTexture.active = mask;
        var maskTex = new Texture2D(mw, mh, TextureFormat.R8, false, false);
        maskTex.ReadPixels(new Rect(0, 0, mw, mh), 0, 0);
        maskTex.Apply();
        RenderTexture.active = null;

        var maskPixels = maskTex.GetRawTextureData<byte>();
        Destroy(maskTex);

        for (int k = 0; k < result.Keypoints.Length; k++)
        {
            if (result.Confidences[k] <= 0f) continue;

            float mx = result.Keypoints[k].x * scaleX;
            float my = result.Keypoints[k].y * scaleY;

            int px = Mathf.Clamp(Mathf.RoundToInt(mx), 0, mw - 1);
            int py = Mathf.Clamp(Mathf.RoundToInt(my), 0, mh - 1);

            float occVal = maskPixels[py * mw + px] / 255f;
            if (occVal > occlusionThreshold)
            {
                result.Confidences[k] = 0f;
            }
        }
    }

    // ── SDF Cache (enables richer edge refinement) ──────────────

    private void TryUpdateSDFCache()
    {
        if (occlusionMaskGen == null) return;
        if (_sdfReadbackPending.done)
        {
            if (!_sdfReadbackPending.hasError)
            {
                _sdfCacheValid = true;
            }
            _sdfReadbackPending = default;
        }

        var df = occlusionMaskGen.DistanceField;
        if (df == null) return;
        if (_sdfReadbackPending.done == false && _sdfReadbackPending.hasError == false)
        {
            // Still waiting on a previous request
            return;
        }

        int size = df.width * df.height;
        if (!_cachedSDF.IsCreated || _cachedSDF.Length != size)
        {
            if (_cachedSDF.IsCreated) _cachedSDF.Dispose();
            _cachedSDF = new NativeArray<float>(size, Allocator.Persistent);
        }

        _sdfReadbackPending = AsyncGPUReadback.RequestIntoNativeArray(ref _cachedSDF, df, 0);
    }

    /// <summary>
    /// WI-4c: Generates a Sobel edge mask from the camera frame at maskResolution,
    /// then dispatches JFA to produce a smooth distance field.  This feeds the
    /// SparsePoseSolver contour SDF term so it can push projected arm silhouette
    /// samples toward detected edges (independent of the bootstrap prior).
    ///
    /// Called every frame; skips if occlusionMaskGen has no JFA shader or if we
    /// already have a fresh SDF from the main pipeline.
    /// </summary>
    private void TryGenerateContourSDF(CameraFrameData frame)
    {
        if (!enableContourSDF) return;
        if (occlusionMaskGen == null || !occlusionMaskGen.HasJFA) return;
        if (_sdfCacheValid && _contourSdfAvailable) return; // already have valid SDF

        var solver = sparsePoseSolver;
        bool contourNeeded = solver != null; // will activate as long as contourSDFWeight > 0
        if (!contourNeeded) return;

        try
        {
            int res = Mathf.Min(occlusionMaskGen.SdfMaxDistance * 4, 128); // target 128×128
            if (res < 32) res = 128;

            // Read camera frame at low resolution
            RenderTexture.active = frame.FrameTexture;
            if (_contourDownsampleTex == null || _contourDownsampleTex.width != res)
            {
                if (_contourDownsampleTex != null) Destroy(_contourDownsampleTex);
                _contourDownsampleTex = new Texture2D(res, res, TextureFormat.RGBA32, false, false);
            }
            _contourDownsampleTex.ReadPixels(new Rect(0, 0, frame.Width, frame.Height), 0, 0);
            _contourDownsampleTex.Apply();
            RenderTexture.active = null;

            // CPU Sobel edge detection on luminance
            var pixels = _contourDownsampleTex.GetPixels32();

            // Create edge mask texture (R8 equivalent via RGBA32, then Blit to RT)
            var edgeMaskTex = new Texture2D(res, res, TextureFormat.R8, false, false);
            var edgePixels = new byte[res * res];

            for (int y = 1; y < res - 1; y++)
            {
                for (int x = 1; x < res - 1; x++)
                {
                    float L(int px, int py)
                    {
                        var c = pixels[py * res + px];
                        return 0.299f * c.r + 0.587f * c.g + 0.114f * c.b;
                    }

                    // Sobel 3×3
                    float gx = -L(x - 1, y - 1) + L(x + 1, y - 1)
                             + -2 * L(x - 1, y)   + 2 * L(x + 1, y)
                             + -L(x - 1, y + 1) + L(x + 1, y + 1);
                    float gy = -L(x - 1, y - 1) - 2 * L(x, y - 1) - L(x + 1, y - 1)
                             + L(x - 1, y + 1) + 2 * L(x, y + 1) + L(x + 1, y + 1);
                    float mag = Mathf.Sqrt(gx * gx + gy * gy);

                    // Threshold: keep strong edges (top 15% of gradient range)
                    byte val = (byte)(Mathf.Clamp01(mag / (255f * 8f)) * 255f);
                    edgePixels[y * res + x] = val;
                }
            }
            edgeMaskTex.SetPixelData(edgePixels, 0);
            edgeMaskTex.Apply();

            // Upload to RT for JFA
            if (_contourEdgeMaskRT == null || _contourEdgeMaskRT.width != res)
            {
                if (_contourEdgeMaskRT != null) { _contourEdgeMaskRT.Release(); Destroy(_contourEdgeMaskRT); }
                _contourEdgeMaskRT = new RenderTexture(res, res, 0, RenderTextureFormat.R8)
                {
                    enableRandomWrite = false,
                    filterMode = FilterMode.Point,
                    name = "ContourEdgeMaskRT"
                };
                _contourEdgeMaskRT.Create();
            }

            Graphics.Blit(edgeMaskTex, _contourEdgeMaskRT);
            Destroy(edgeMaskTex);

            // Run JFA → populates occlusionMaskGen.DistanceField
            occlusionMaskGen.GenerateDistanceField(_contourEdgeMaskRT);
            _contourSdfAvailable = true;
        }
        catch (System.Exception ex)
        {
            Debug.LogWarning($"[KeypointDetector2D] Contour SDF generation error (suppressed): {ex.Message}");
        }
    }

    private float SampleCachedSDF(int x, int y, int dfW, int dfH)
    {
        if (!_sdfCacheValid || !_cachedSDF.IsCreated) return 0f;
        x = Mathf.Clamp(x, 0, dfW - 1);
        y = Mathf.Clamp(y, 0, dfH - 1);
        return _cachedSDF[y * dfW + x];
    }

    /// <summary>
    /// Exposes the cached SDF data for use by <see cref="SparsePoseSolver"/> contour term.
    /// Returns true if a valid SDF readback is available this frame.
    /// </summary>
    public bool TryGetCachedSDF(out NativeArray<float> sdfData, out int width, out int height)
    {
        if (_sdfCacheValid && _cachedSDF.IsCreated)
        {
            sdfData = _cachedSDF;
            if (occlusionMaskGen != null && occlusionMaskGen.DistanceField != null)
            {
                width  = occlusionMaskGen.DistanceField.width;
                height = occlusionMaskGen.DistanceField.height;
                return true;
            }
        }
        sdfData = default;
        width   = 0;
        height  = 0;
        return false;
    }

    /// <summary>
    /// Bilinear-interpolated SDF sample at floating-point pixel coordinates (0,width-1 × 0,height-1).
    /// Returns 0 if SDF cache is invalid or coordinates are out of bounds.
    /// </summary>
    public float SampleSDFBilinear(float u, float v)
    {
        if (!_sdfCacheValid || !_cachedSDF.IsCreated) return 0f;
        if (occlusionMaskGen == null || occlusionMaskGen.DistanceField == null) return 0f;

        int w = occlusionMaskGen.DistanceField.width;
        int h = occlusionMaskGen.DistanceField.height;
        if (w <= 0 || h <= 0) return 0f;

        // Clamp to texture bounds (exclusive for interpolation, inclusive for edges)
        u = Mathf.Clamp(u, 0f, w - 1f);
        v = Mathf.Clamp(v, 0f, h - 1f);

        int x0 = Mathf.FloorToInt(u);
        int y0 = Mathf.FloorToInt(v);
        int x1 = Mathf.Min(x0 + 1, w - 1);
        int y1 = Mathf.Min(y0 + 1, h - 1);

        float fx = u - x0;
        float fy = v - y0;

        float s00 = _cachedSDF[y0 * w + x0];
        float s10 = _cachedSDF[y0 * w + x1];
        float s01 = _cachedSDF[y1 * w + x0];
        float s11 = _cachedSDF[y1 * w + x1];

        return Mathf.Lerp(Mathf.Lerp(s00, s10, fx), Mathf.Lerp(s01, s11, fx), fy);
    }

    // ── Detection Merging ───────────────────────────────────────

    private bool HasSufficientConfidence(KeypointDetectionResult result)
    {
        if (result.Keypoints == null || result.Keypoints.Length == 0) return false;
        float sum = 0f;
        foreach (var c in result.Confidences) sum += c;
        return sum / result.Confidences.Length >= sentisMinConfidence;
    }

    private static float AverageConf(KeypointDetectionResult result)
    {
        if (result.Keypoints == null || result.Keypoints.Length == 0) return 0f;
        float sum = 0f;
        foreach (var c in result.Confidences) sum += c;
        return sum / result.Confidences.Length;
    }

    private KeypointDetectionResult MergeDetections(KeypointDetectionResult sentis, KeypointDetectionResult bootstrap)
    {
        int n = Mathf.Min(sentis.Keypoints.Length, bootstrap.Keypoints.Length);
        var mergedKP  = new Vector2[n];
        var mergedCnf = new float[n];

        for (int i = 0; i < n; i++)
        {
            // Weighted blend: trust Sentis where confidence is high, bootstrap where Sentis is low
            float wS = Mathf.Clamp01(sentis.Confidences[i] * 2f - 0.3f); // 0 at conf=0.15, 1 at conf=0.65
            mergedKP[i]  = Vector2.Lerp(bootstrap.Keypoints[i], sentis.Keypoints[i], wS);
            mergedCnf[i] = Mathf.Max(sentis.Confidences[i], bootstrap.Confidences[i] * 0.7f);
        }

        return new KeypointDetectionResult
        {
            Keypoints       = mergedKP,
            Confidences     = mergedCnf,
            Timestamp       = sentis.Timestamp,
            Intrinsics      = sentis.Intrinsics,
            InferenceTimeMs = sentis.InferenceTimeMs,
            CameraToWorld   = sentis.CameraToWorld,
        };
    }

    // ── Editor Simulation ───────────────────────────────────────

#if UNITY_EDITOR
    private KeypointDetectionResult EditorSimulateDetections(CameraFrameData frame)
    {
        if (keypoints3D == null || keypoints3D.Length == 0)
        {
            keypoints3D = GenerateDefaultKeypoints();
        }
        if (keypoints3D == null || !_priorsValid) return default;

        int n    = keypoints3D.Length;
        var kps  = new Vector2[n];
        var conf = new float[n];

        for (int k = 0; k < n; k++)
        {
            Vector2 proj = ProjectKeypoint(keypoints3D[k], frame.Intrinsics, frame.CameraToWorld);
            if (float.IsNegativeInfinity(proj.x))
            {
                kps[k]  = Vector2.negativeInfinity;
                conf[k] = 0f;
                continue;
            }

            // Add Gaussian noise to simulate detector uncertainty
            float nx = GaussianNoise() * editorSimNoisePx;
            float ny = GaussianNoise() * editorSimNoisePx;
            kps[k]  = new Vector2(proj.x + nx, proj.y + ny);
            conf[k] = Mathf.Exp(-editorSimNoisePx * 0.1f); // higher noise → lower conf
        }

        return new KeypointDetectionResult
        {
            Keypoints       = kps,
            Confidences     = conf,
            Timestamp       = frame.Timestamp,
            Intrinsics      = frame.Intrinsics,
            InferenceTimeMs = 0f,
            CameraToWorld   = frame.CameraToWorld,
        };
    }

    private static float GaussianNoise()
    {
        // Box-Muller transform
        float u1 = UnityEngine.Random.value;
        float u2 = UnityEngine.Random.value;
        return Mathf.Sqrt(-2f * Mathf.Log(Mathf.Max(u1, 0.0001f))) * Mathf.Sin(2f * Mathf.PI * u2);
    }
#endif

    // ── Public Helpers ──────────────────────────────────────────

    /// <summary>
    /// Number of valid (in-frame, non-occluded, confident) keypoints in the last result.
    /// </summary>
    public int GetInlierCount()
    {
        if (lastResult.Keypoints == null) return 0;
        int count = 0;
        for (int i = 0; i < lastResult.Keypoints.Length; i++)
        {
            if (lastResult.Confidences[i] > 0.3f &&
                !float.IsNegativeInfinity(lastResult.Keypoints[i].x) &&
                lastResult.Keypoints[i].x >= 0 && lastResult.Keypoints[i].y >= 0)
                count++;
        }
        return count;
    }
}

// ── Data Structures ─────────────────────────────────────────────

/// <summary>
/// Whether a 3D keypoint belongs to the robot base or the forearm.
/// Forearm keypoints are transformed by the hinge angle during pose solving.
/// </summary>
public enum KeypointGroup { Base, Forearm }

/// <summary>
/// A 3D keypoint defined in the robot base's local space.
/// Used by the bootstrap detector, editor-sim stub, and sparse pose solver.
/// </summary>
[Serializable]
public struct DetectorKeypoint3D
{
    [Tooltip("Human-readable label for debugging.")]
    public string name;

    [Tooltip("Position in the robot base's local coordinate frame (anchor-aligned world axes).")]
    public Vector3 localPosition;

    [Tooltip("Whether this keypoint is on the base or forearm (transformed by hinge angle).")]
    public KeypointGroup group;

    [Tooltip("Minimum confidence threshold for this keypoint to be considered valid.")]
    [Range(0f, 1f)]
    public float minConfidence;
}

public struct KeypointDetectionResult
{
    public Vector2[] Keypoints;
    public float[]  Confidences;
    public CameraIntrinsics Intrinsics;
    public float Timestamp;
    public float InferenceTimeMs;
    public Matrix4x4 CameraToWorld;
}
