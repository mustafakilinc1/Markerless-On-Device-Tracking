// ──────────────────────────────────────────────────────────────
// OcclusionMaskGenerator.cs
// Generates a per-frame occlusion mask texture (R8) for the
// tracking pipeline.  Marks pixels occluded by:
//   1. Virtual tools (GameObjects tagged "VirtualTool")
//   2. User's hands (via XR hand-tracking joint positions)
//
// The mask prevents occluded regions from contributing to the
// splat‑silhouette tracking loss (EgoGaussian‑style gradient
// masking).
//
// Phase 1 upgrade: now hosts the Jump Flood Algorithm (JFA)
// dispatch for converting the raw edge mask into a smooth
// distance field.  This replaces the old box-blur approach
// with mathematically correct distance gradients.
// ──────────────────────────────────────────────────────────────

using UnityEngine;
using UnityEngine.Rendering;
using System.Collections.Generic;

public class OcclusionMaskGenerator : MonoBehaviour
{
    // ── Inspector ───────────────────────────────────────────────

    [Header("Occlusion Mask Settings")]
    [Tooltip("Enable hand-tracking occlusion masking.")]
    [SerializeField] private bool enableHandMasking = true;
    [Tooltip("Enable virtual tool occlusion masking.")]
    [SerializeField] private bool enableToolMasking = false;
    [Tooltip("Hand joint capsule radius for mask projection (meters).")]
    [SerializeField] private float handRadiusPadding = 0.02f;
    [Tooltip("Tag used to identify virtual tool GameObjects.")]
    [SerializeField] private string virtualToolTag = "VirtualTool";

    [Header("Mask Output")]
    [Tooltip("Resolution of the occlusion mask (should match tracking resolution).")]
    [SerializeField] private int maskResolution = 128;

    [Header("JFA Distance Field (Phase 1)")]
    [Tooltip("Compute shader for Jump Flood Algorithm distance transform.")]
    [SerializeField] private ComputeShader jfaComputeShader;
    [Tooltip("Maximum distance in pixels to normalise the SDF.  Pixels beyond this saturate to 1.")]
    [Range(4, 128)]
    [SerializeField] private int sdfMaxDistance = 32;

    // ── Public Properties ───────────────────────────────────────

    /// <summary>The per-frame occlusion mask texture (R8, cleared to 0 each frame).
    /// Reading it is what keeps the mask being rendered — see <see cref="MaskIdleFrames"/>.</summary>
    public RenderTexture OcclusionMask
    {
        get
        {
            _lastMaskReadFrame = Time.frameCount;
            return _occlusionMaskRT;
        }
    }

    // The only readers are the legacy KeypointDetector2D and SplatPoseOptimizer's dense
    // GN path; the forearm pipeline (SparseAnalytic backend) reads neither. Rendering the
    // mask unconditionally cost a reflection walk over both hands' bones plus a command
    // buffer every LateUpdate for nobody. Stop after this many frames without a read;
    // the first read restarts it (that frame sees the previous, possibly empty, mask).
    private const int MaskIdleFrames = 30;
    private int _lastMaskReadFrame = int.MinValue / 2;

    /// <summary>The distance field texture (R_Float) produced by the JFA pass.</summary>
    public RenderTexture DistanceField => _distanceFieldRT;

    /// <summary>Maximum distance value (in pixels) stored in the SDF.</summary>
    public int SdfMaxDistance => sdfMaxDistance;

    /// <summary>Whether the JFA compute shader is assigned and ready.</summary>
    public bool HasJFA => jfaComputeShader != null;

    // ── Private State ───────────────────────────────────────────

    private RenderTexture _occlusionMaskRT;
    private RenderTexture _distanceFieldRT;
    private RenderTexture _jfaSeedRT0;
    private RenderTexture _jfaSeedRT1;
    private bool _jfaRTsInitialised;
    private Camera _trackingCam;
    private CommandBuffer _cmd;
    private List<GameObject> _virtualToolCache = new List<GameObject>();
    private float _toolCacheRefreshTime;
    private const float ToolCacheInterval = 1.0f;

    // Hand joint tracking state
    private bool _handTrackingAvailable;
    private Vector3[] _handJointPositions = new Vector3[52]; // OVR / XR standard joint count × 2 hands

#if UNITY_ANDROID && !UNITY_EDITOR
    // Cached OVRHand[] (2026-07-12): FindObjectsByType<OVRHand> is an expensive
    // scene-wide scan and was being called once per LateUpdate (mask fill) AND
    // once per ForearmKeypointDetector detection cycle (occlusion veto) — on
    // Quest 3 this measurably added up. Hands are refreshed on the same interval
    // as _virtualToolCache; instances rarely change at runtime.
    private OVRHand[] _handCache = System.Array.Empty<OVRHand>();
    private float _handCacheRefreshTime = float.NegativeInfinity;
    private const float HandCacheInterval = 1.0f;

    private OVRHand[] GetCachedHands()
    {
        if (Time.time - _handCacheRefreshTime > HandCacheInterval)
        {
            _handCache = FindObjectsByType<OVRHand>(FindObjectsSortMode.None);
            _handCacheRefreshTime = Time.time;
        }
        return _handCache;
    }
#endif

    // Cached reflection PropertyInfo (2026-07-12): GetType().GetProperty(name) does a
    // metadata lookup every call; the underlying OVRHand/OVRBone types never change
    // across calls in this codebase, so resolve each property once and reuse.
    private static System.Reflection.PropertyInfo _bonesPropCache;
    private static System.Type _bonesPropCacheType;
    private static System.Reflection.PropertyInfo _boneTransformPropCache;
    private static System.Type _boneTransformPropCacheType;

    // ── Lifecycle ───────────────────────────────────────────────

    private void Start()
    {
        EnsureMaskRT();
        _trackingCam = Camera.main;
        _cmd = new CommandBuffer { name = "OcclusionMaskGen" };
    }

    private void OnDestroy()
    {
        if (_occlusionMaskRT != null) { _occlusionMaskRT.Release(); Destroy(_occlusionMaskRT); }
        ReleaseJFARTs();
        _cmd?.Dispose();
    }

    private void LateUpdate()
    {
        if (!enableHandMasking && !enableToolMasking) return;
        if (Time.frameCount - _lastMaskReadFrame > MaskIdleFrames) return;

        try
        {
            EnsureMaskRT();
            if (_occlusionMaskRT == null) return;

            _cmd.Clear();
            _cmd.SetRenderTarget(_occlusionMaskRT);
            _cmd.ClearRenderTarget(false, true, Color.clear);

            if (enableToolMasking)
                DrawToolOcclusion();

            if (enableHandMasking)
                DrawHandOcclusion();

            Graphics.ExecuteCommandBuffer(_cmd);
        }
        catch (System.Exception ex)
        {
            // Hand/tool occlusion is a diagnostic aid; never let it crash the app.
            Debug.LogWarning($"[OcclusionMaskGen] LateUpdate error (suppressed): {ex.Message}");
        }
    }

    // ── RT Management ───────────────────────────────────────────

    private void EnsureMaskRT()
    {
        if (_occlusionMaskRT != null
            && _occlusionMaskRT.width == maskResolution
            && _occlusionMaskRT.height == maskResolution)
            return;

        if (_occlusionMaskRT != null) { _occlusionMaskRT.Release(); Destroy(_occlusionMaskRT); }

        _occlusionMaskRT = new RenderTexture(maskResolution, maskResolution, 0, RenderTextureFormat.R8)
        {
            enableRandomWrite = false,
            filterMode = FilterMode.Bilinear,
            wrapMode = TextureWrapMode.Clamp,
            name = "OcclusionMaskRT"
        };
        _occlusionMaskRT.Create();
    }

    // ── JFA Distance Field (Phase 1 upgrade) ────────────────────

    private void EnsureJFARTs(int width, int height)
    {
        if (_jfaRTsInitialised
            && _jfaSeedRT0 != null && _jfaSeedRT0.width == width && _jfaSeedRT0.height == height
            && _jfaSeedRT1 != null && _jfaSeedRT1.width == width && _jfaSeedRT1.height == height
            && _distanceFieldRT != null && _distanceFieldRT.width == width && _distanceFieldRT.height == height)
            return;

        ReleaseJFARTs();

        RenderTextureDescriptor descSeed = new RenderTextureDescriptor(width, height, RenderTextureFormat.RGInt, 0)
        {
            enableRandomWrite = true,
            sRGB = false
        };

        _jfaSeedRT0 = new RenderTexture(descSeed) { name = "JFASeed0", filterMode = FilterMode.Point, wrapMode = TextureWrapMode.Clamp };
        _jfaSeedRT0.Create();

        _jfaSeedRT1 = new RenderTexture(descSeed) { name = "JFASeed1", filterMode = FilterMode.Point, wrapMode = TextureWrapMode.Clamp };
        _jfaSeedRT1.Create();

        RenderTextureDescriptor descDF = new RenderTextureDescriptor(width, height, RenderTextureFormat.RFloat, 0)
        {
            enableRandomWrite = true,
            sRGB = false
        };

        _distanceFieldRT = new RenderTexture(descDF) { name = "DistanceField", filterMode = FilterMode.Bilinear, wrapMode = TextureWrapMode.Clamp };
        _distanceFieldRT.Create();

        _jfaRTsInitialised = true;
    }

    private void ReleaseJFARTs()
    {
        if (_jfaSeedRT0 != null) { _jfaSeedRT0.Release(); Destroy(_jfaSeedRT0); _jfaSeedRT0 = null; }
        if (_jfaSeedRT1 != null) { _jfaSeedRT1.Release(); Destroy(_jfaSeedRT1); _jfaSeedRT1 = null; }
        if (_distanceFieldRT != null) { _distanceFieldRT.Release(); Destroy(_distanceFieldRT); _distanceFieldRT = null; }
        _jfaRTsInitialised = false;
    }

    /// <summary>
    /// Converts a raw edge mask to a smooth distance field using
    /// the Jump Flood Algorithm.
    /// Called by <see cref="SplatPoseOptimizer"/> after the Sobel
    /// edge-detection pass.
    /// </summary>
    /// <param name="edgeMask">Source R8 edge mask (1.0 = edge).  Must match maskResolution.</param>
    public void GenerateDistanceField(RenderTexture edgeMask)
    {
        if (jfaComputeShader == null)
        {
            Debug.LogWarning("[OcclusionMaskGen] JFA compute shader not assigned — distance field not generated.");
            return;
        }

        try
        {
            GenerateDistanceFieldImpl(edgeMask);
        }
        catch (System.Exception ex)
        {
            Debug.LogWarning($"[OcclusionMaskGen] JFA error (suppressed): {ex.Message}");
            _distanceFieldRT = null;
        }
    }

    private void GenerateDistanceFieldImpl(RenderTexture edgeMask)
    {

        int w = edgeMask.width;
        int h = edgeMask.height;
        EnsureJFARTs(w, h);

        // ── Pass 0: Initialise seeds → RT0 ───────────────────
        int kInit = jfaComputeShader.FindKernel("InitializeSeeds");
        jfaComputeShader.SetTexture(kInit, "_SeedTextureWrite", _jfaSeedRT0);
        jfaComputeShader.SetTexture(kInit, "_EdgeMask", edgeMask);
        jfaComputeShader.SetInts("_TexSize", w, h);
        jfaComputeShader.Dispatch(kInit, Mathf.CeilToInt(w / 8f), Mathf.CeilToInt(h / 8f), 1);

        // ── JFA propagation passes ───────────────────────────
        // Proper ping-pong: read from one RT, write to the other.
        // The shader reads _SeedTextureRead and writes _SeedTextureWrite —
        // no read-write aliasing, so there is no race condition within
        // or across thread groups.
        int kProp = jfaComputeShader.FindKernel("PropagateSeeds");
        int maxDim = Mathf.Max(w, h);
        int step = 1;
        while (step < maxDim) step <<= 1;
        step >>= 1; // largest power-of-two ≤ maxDim

        bool pingPong = false;
        for (; step >= 1; step >>= 1)
        {
            RenderTexture readRT  = pingPong ? _jfaSeedRT1 : _jfaSeedRT0;
            RenderTexture writeRT = pingPong ? _jfaSeedRT0 : _jfaSeedRT1;

            jfaComputeShader.SetTexture(kProp, "_SeedTextureRead", readRT);
            jfaComputeShader.SetTexture(kProp, "_SeedTextureWrite", writeRT);
            jfaComputeShader.SetTexture(kProp, "_EdgeMask", edgeMask);
            jfaComputeShader.SetInt("_StepSize", step);
            jfaComputeShader.SetInts("_TexSize", w, h);
            jfaComputeShader.Dispatch(kProp, Mathf.CeilToInt(w / 8f), Mathf.CeilToInt(h / 8f), 1);

            pingPong = !pingPong;
        }

        // After the loop, the result lives in whichever RT was written last.
        // Tracing: pingPong=false → read=RT0, write=RT1; pingPong=true → read=RT1, write=RT0.
        // The write target of the last iteration is the opposite of the final pingPong value,
        // i.e. pingPong=true means the last write went to RT1, pingPong=false → last write to RT0.
        RenderTexture finalSeed = pingPong ? _jfaSeedRT1 : _jfaSeedRT0;

        // ── Final pass: compute distance field ───────────────
        int kDist = jfaComputeShader.FindKernel("ComputeDistanceField");
        jfaComputeShader.SetTexture(kDist, "_SeedTextureRead", finalSeed);
        jfaComputeShader.SetTexture(kDist, "_DistanceField", _distanceFieldRT);
        jfaComputeShader.SetInts("_TexSize", w, h);
        jfaComputeShader.SetInt("_MaxDistance", sdfMaxDistance);
        jfaComputeShader.Dispatch(kDist, Mathf.CeilToInt(w / 8f), Mathf.CeilToInt(h / 8f), 1);
    }

    // ── Tool Occlusion ──────────────────────────────────────────

    private void DrawToolOcclusion()
    {
        // Refresh virtual tool cache periodically
        if (Time.time - _toolCacheRefreshTime > ToolCacheInterval)
        {
            _virtualToolCache.Clear();
            var allObjects = FindObjectsByType<GameObject>(FindObjectsSortMode.None);
            foreach (var go in allObjects)
            {
                if (go.CompareTag(virtualToolTag))
                    _virtualToolCache.Add(go);
            }
            _toolCacheRefreshTime = Time.time;
        }

        if (_trackingCam == null) return;

        foreach (var tool in _virtualToolCache)
        {
            if (tool == null) continue;

            // Try to get bounds from a renderer or collider
            Bounds bounds;
            if (TryGetToolBounds(tool, out bounds))
            {
                DrawBoundsOcclusion(bounds);
            }
        }
    }

    private bool TryGetToolBounds(GameObject go, out Bounds bounds)
    {
        var renderer = go.GetComponentInChildren<Renderer>();
        if (renderer != null)
        {
            bounds = renderer.bounds;
            return true;
        }

        var collider = go.GetComponentInChildren<Collider>();
        if (collider != null)
        {
            bounds = collider.bounds;
            return true;
        }

        bounds = new Bounds();
        return false;
    }

    private void DrawBoundsOcclusion(Bounds bounds)
    {
        // Project the bounding box corners onto the camera image plane
        Vector3[] corners = new Vector3[8];
        Vector3 center = bounds.center;
        Vector3 extents = bounds.extents;

        corners[0] = center + new Vector3(-extents.x, -extents.y, -extents.z);
        corners[1] = center + new Vector3( extents.x, -extents.y, -extents.z);
        corners[2] = center + new Vector3(-extents.x,  extents.y, -extents.z);
        corners[3] = center + new Vector3( extents.x,  extents.y, -extents.z);
        corners[4] = center + new Vector3(-extents.x, -extents.y,  extents.z);
        corners[5] = center + new Vector3( extents.x, -extents.y,  extents.z);
        corners[6] = center + new Vector3(-extents.x,  extents.y,  extents.z);
        corners[7] = center + new Vector3( extents.x,  extents.y,  extents.z);

        // Project to screen and find axis-aligned screen-space bounds
        Vector2 screenMin = Vector2.one * float.MaxValue;
        Vector2 screenMax = Vector2.one * float.MinValue;

        foreach (var corner in corners)
        {
            Vector3 screenPos = _trackingCam.WorldToScreenPoint(corner);
            if (screenPos.z <= 0) continue; // behind camera

            Vector2 ssPos = new Vector2(screenPos.x / Screen.width, screenPos.y / Screen.height);
            screenMin = Vector2.Min(screenMin, ssPos);
            screenMax = Vector2.Max(screenMax, ssPos);
        }

        // If valid projection, fill the screen-aligned region in the mask
        if (screenMin.x <= screenMax.x && screenMin.y <= screenMax.y)
        {
            FillMaskRegion(screenMin, screenMax);
        }
    }

    // ── Hand Occlusion ──────────────────────────────────────────

    private void DrawHandOcclusion()
    {
        if (_trackingCam == null) return;

        int jointCount = 0;

#if UNITY_ANDROID && !UNITY_EDITOR
        try
        {
            // Query OVRHand for joint positions
            var hands = GetCachedHands();
            foreach (var hand in hands)
            {
                if (hand == null || !hand.IsTracked) continue;
                GetOVRHandJoints(hand, ref jointCount);
            }
        }
        catch (System.Exception ex)
        {
            Debug.LogWarning($"[OcclusionMaskGen] Hand tracking query error (suppressed): {ex.Message}");
        }
#endif

        // If no joints collected, attempt generic fallback
        if (jointCount == 0)
        {
            TryGenericHandBounds();
        }
    }

    private void GetOVRHandJoints(Component hand, ref int count)
    {
        try
        {
            // IsTracked was already checked (directly, not via reflection) by the
            // caller before invoking this — no need to re-check here.
            int start = count;
            CollectHandJoints(hand, _handJointPositions, ref count);

            // Draw capsules between consecutive joints of THIS hand (finger segments)
            for (int i = start + 1; i < count; i++)
            {
                DrawJointCapsule(_handJointPositions[i - 1], _handJointPositions[i], handRadiusPadding);
            }
        }
        catch (System.Exception ex)
        {
            Debug.LogWarning($"[OcclusionMaskGen] GetOVRHandJoints error (suppressed): {ex.Message}");
        }
    }

    /// <summary>
    /// Reflection bone walk used by the hand-mask fill path. Uses reflection to
    /// access OVRHand joint positions without hard-linking the Oculus Integration
    /// package at compile time.
    /// </summary>
    private static void CollectHandJoints(Component hand, Vector3[] buffer, ref int count)
    {
        var handType = hand.GetType();
        if (_bonesPropCacheType != handType)
        {
            _bonesPropCache = handType.GetProperty("Bones");
            _bonesPropCacheType = handType;
        }
        if (_bonesPropCache == null) return;

        var bones = _bonesPropCache.GetValue(hand) as System.Collections.IList;
        if (bones == null) return;

        for (int i = 0; i < bones.Count && count < buffer.Length; i++)
        {
            var bone = bones[i];
            if (bone == null) continue;

            var boneType = bone.GetType();
            if (_boneTransformPropCacheType != boneType)
            {
                _boneTransformPropCache = boneType.GetProperty("Transform");
                _boneTransformPropCacheType = boneType;
            }
            var t = _boneTransformPropCache != null ? _boneTransformPropCache.GetValue(bone) as Transform : null;
            if (t != null)
                buffer[count++] = t.position;
        }
    }

    private void DrawJointCapsule(Vector3 from, Vector3 to, float radius)
    {
        // Project both joint positions to screen space
        Vector3 screenA = _trackingCam.WorldToScreenPoint(from);
        Vector3 screenB = _trackingCam.WorldToScreenPoint(to);
        if (screenA.z <= 0 && screenB.z <= 0) return;

        Vector2 ssA = new Vector2(screenA.x / Screen.width, screenA.y / Screen.height);
        Vector2 ssB = new Vector2(screenB.x / Screen.width, screenB.y / Screen.height);

        // Compute axis-aligned bounding box of the projected capsule
        // Add padding proportional to projected radius
        float avgDepth = (screenA.z + screenB.z) * 0.5f;
        float pixelRadius = radius / Mathf.Max(avgDepth, 0.01f) * 0.5f;
        Vector2 pad = new Vector2(pixelRadius, pixelRadius);

        Vector2 min = Vector2.Min(ssA, ssB) - pad;
        Vector2 max = Vector2.Max(ssA, ssB) + pad;

        FillMaskRegion(min, max);
    }

    private void TryGenericHandBounds()
    {
        // Fallback: if no hand tracking data available, try to get
        // bounds from hand GameObjects (e.g., XR controller/hand models)
        var handObjects = FindObjectsByType<Transform>(FindObjectsSortMode.None);
        foreach (var t in handObjects)
        {
            if (t.name.Contains("Hand", System.StringComparison.OrdinalIgnoreCase))
            {
                var r = t.GetComponent<Renderer>();
                if (r != null)
                {
                    DrawBoundsOcclusion(r.bounds);
                }
            }
        }
    }

    // ── Mask Fill Utility ───────────────────────────────────────

    /// <summary>
    /// Fills a rectangular region of the mask via a scissor-rect clear on the
    /// shared CommandBuffer (recorded here, submitted once per frame by
    /// LateUpdate). Deliberately NOT using GL.Begin/GL.End immediate-mode
    /// quads: that call sequence is not supported alongside URP's
    /// Scriptable Render Pipeline on Quest and caused a native GPU-driver
    /// crash the first time this path executed (hand tracking becoming
    /// active — with a controller held, OVRHand.IsTracked is false so
    /// DrawHandOcclusion never reached this code, masking the bug until
    /// the controller→hand-tracking switch).
    /// uvMin/uvMax use Unity's screen-space convention (origin bottom-left,
    /// Y up), which also matches CommandBuffer's scissor-rect convention —
    /// no manual flip needed.
    /// </summary>
    private void FillMaskRegion(Vector2 uvMin, Vector2 uvMax)
    {
        // Clamp to [0,1]
        uvMin = Vector2.Max(uvMin, Vector2.zero);
        uvMax = Vector2.Min(uvMax, Vector2.one);

        if (uvMin.x >= uvMax.x || uvMin.y >= uvMax.y) return;

        int x = Mathf.FloorToInt(uvMin.x * maskResolution);
        int y = Mathf.FloorToInt(uvMin.y * maskResolution);
        int w = Mathf.CeilToInt((uvMax.x - uvMin.x) * maskResolution);
        int h = Mathf.CeilToInt((uvMax.y - uvMin.y) * maskResolution);
        if (w <= 0 || h <= 0) return;

        _cmd.EnableScissorRect(new Rect(x, y, w, h));
        _cmd.ClearRenderTarget(false, true, Color.white);
        _cmd.DisableScissorRect();
    }
}
