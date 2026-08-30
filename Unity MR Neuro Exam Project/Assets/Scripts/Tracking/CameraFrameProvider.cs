// ──────────────────────────────────────────────────────────────
// CameraFrameProvider.cs
// Captures frames from Quest passthrough cameras for 3DGS
// visual tracking.
//
// On Quest (Android):
//   Uses Meta.XR.PassthroughCameraAccess (MR Utility Kit) which
//   leverages the XR_METAX1_passthrough_camera_data OpenXR
//   extension.  This is the ONLY reliable way to access the
//   passthrough camera on Horizon OS — the standard Android
//   Camera2 API is virtualized and silently drops frames.
//   Frames arrive as Color32[] and are uploaded to a GPU
//   RenderTexture.
//
// Camera intrinsics & pose are provided directly by the
// PassThroughCameraAccess component — no Java bridge needed.
//
// In Editor:
//   Simulates camera input with a checkerboard pattern for
//   testing the tracking pipeline without a headset.
//
// Architecture:
//   PassthroughCameraAccess → GetColors() → NativeArray<Color32>
//       → reusable Color32[] buffer → Texture2D → RenderTexture
//       → FireFrameEvent → OnNewFrame event → SplatPoseOptimizer → SGD
//
//   PassthroughCameraAccess.GetCameraPose() (every frame)
//       → updates _lensRotation → applied in GetCameraToWorldMatrix()
//       & ScreenPointToWorldRay() for accurate camera-space transforms.
//
//   PassthroughCameraAccess.Intrinsics
//       → CameraPropertiesChanged event → consumers
//
//   OVRPlugin.GetNodePoseStateImmediate() (low-latency head pose)
//       → used in GetHeadPose() with Transform fallback
// ──────────────────────────────────────────────────────────────

using System;
using Meta.XR;
using Unity.Collections;
using UnityEngine;

public class CameraFrameProvider : MonoBehaviour
{
    // ── Events ──────────────────────────────────────────────────

    public event Action<CameraFrameData> OnNewFrame;
    public event Action<CameraPropertiesData> CameraPropertiesChanged;
    public event Action OnCameraUnavailable;

    // ── Public State ────────────────────────────────────────────

    public bool IsStreaming { get; private set; }
    public float FrameTimestamp { get; private set; }
    public CameraIntrinsics Intrinsics { get; private set; }

    // ── Inspector ───────────────────────────────────────────────

    [Header("XR Tracking Source")]
    [Tooltip("The head tracking transform (OVRCameraRig > TrackingSpace > CenterEyeAnchor, or XR Origin > Camera Offset > Main Camera).\nAuto-detected from OVRCameraRig / XROrigin if left null.")]
    [SerializeField] private Transform headTransform;
    [Tooltip("Physical offset from head tracking origin to the passthrough camera sensor.\nQuest 3: ~0.03m forward, ~0.015m up. Set to zero if your head reference already includes camera position.")]
    [SerializeField] private Vector3 headToCameraOffset = Vector3.zero;

    [Header("Configuration")]
    [Tooltip("Tracking resolution. Lower = faster, higher = more accurate. Quest 3 passthrough native: 1280x960 (4:3).")]
    [SerializeField] private int trackingWidth = 1280;
    [SerializeField] private int trackingHeight = 960;

    // One-shot guard for the camera_intrinsics.json dump (see DumpIntrinsicsToDisk).
    private bool _intrinsicsDumped;
    [Tooltip("Raised 10→30 then REVERTED to 10 same day (2026-07-12): on-device the " +
             "detector's own per-cycle cost (crop/preprocess + Sentis inference, " +
             "~270-300ms measured on Quest 3 hardware — far above the ~12ms seen in " +
             "the editor) already gates detection throughput to ~3.5 Hz regardless of " +
             "camera input rate (BeginDetect is skipped via inferState while busy), so " +
             "30 Hz gave zero extra detections and only added needless passthrough " +
             "capture/blit GPU work every camera frame. That, PLUS a legacy component " +
             "(SplatPoseOptimizer — see KalmanPoseFusion) also unconditionally " +
             "subscribed to every camera frame, tripled its own GPU load too, and the " +
             "app collapsed to ~18 fps. Do not raise this again without first profiling " +
             "the detector's per-cycle GPU cost on-device.")]
    [SerializeField] private int requestedFPS = 10;

    [Header("Latency Compensation")]
    [Tooltip("Estimated passthrough camera latency in seconds (Quest 3 ≈ 20-40ms).")]
    [SerializeField] private float passthroughLatency = 0.025f;
    public float PassthroughLatency => passthroughLatency;

#pragma warning disable CS0414
    [Header("Editor Simulation")]
    [Tooltip("Use simulated frames instead of a real camera. Useful for testing in the Unity Editor.")]
    [SerializeField] private bool simulateInEditor = true;
#pragma warning restore CS0414

    // ── Private ─────────────────────────────────────────────────

    // Passthrough camera access (Meta MRUK — XR_METAX1_passthrough_camera_data)
    private PassthroughCameraAccess _passthroughCamera;

    // Legacy — kept for Editor simulation and fallback
    private WebCamTexture _webCamTexture;
    private bool _permissionDenied;
    private bool _initialized;
    private bool _loggedFirstFrame;
    private bool _intrinsicsPublished;
    private bool _dimensionWarningLogged;
    private int _framesCheckedNoFrame;
    private float _lastFrameCheckLogTime;

    // GPU
    private RenderTexture _gpuFrameRT;
    private Texture2D _frameTex;       // receives Color32[] from PassthroughCameraAccess

    // ── Camera lens rotation (from GetCameraPose()) ──────────────
    // The passthrough cameras have a non-trivial rotation offset from
    // the head tracking origin (LENS_POSE_ROTATION in CameraCharacteristics).
    // Must be applied when computing camera-to-world transforms.
    // Mirrors Meta sample: CameraToWorldManager uses GetCameraPose() directly.
    private Quaternion _lensRotation = Quaternion.identity;

    // ── Reusable frame buffer (avoids ~5 MB GC allocation per frame) ─
    private Color32[] _frameColorBuffer;

    // ── Latency compensation state ──────────────────────────────
    private Vector3 _lastHeadPos;
    private Quaternion _lastHeadRot;
    private Vector3 _headLinearVelocity;
    private bool _headStateValid;

    // ── Intrinsics scaling cache ─────────────────────────────────
    private CameraIntrinsics _cachedScaledIntrinsics;
    private int _cachedScaleW, _cachedScaleH;

    // ── Lifecycle ───────────────────────────────────────────────

    private System.Collections.IEnumerator Start()
    {
#if UNITY_EDITOR
        if (simulateInEditor)
        {
            InitializeEditorSimulation();
            yield break;
        }
#endif

#if UNITY_ANDROID && !UNITY_EDITOR
        // Request runtime permission (Meta's HEADSET_CAMERA permission)
        const string headsetPerm = "horizonos.permission.HEADSET_CAMERA";

        if (!UnityEngine.Android.Permission.HasUserAuthorizedPermission(headsetPerm))
        {
            Debug.Log("[CameraFrameProvider] Requesting HEADSET_CAMERA runtime permission...");
            UnityEngine.Android.Permission.RequestUserPermission(headsetPerm);

            float deadline = Time.time + 5f;
            while (!UnityEngine.Android.Permission.HasUserAuthorizedPermission(headsetPerm))
            {
                if (Time.time > deadline)
                {
                    Debug.LogError("[CameraFrameProvider] HEADSET_CAMERA permission denied or timed out.");
                    _permissionDenied = true;
                    OnCameraUnavailable?.Invoke();
                    yield break;
                }
                yield return null;
            }
        }

        // Find or create PassthroughCameraAccess
        _passthroughCamera = GetComponent<PassthroughCameraAccess>();
        if (_passthroughCamera == null)
            _passthroughCamera = FindFirstObjectByType<PassthroughCameraAccess>();

        if (_passthroughCamera == null)
        {
            // Add it to this GameObject if not found in scene
            _passthroughCamera = gameObject.AddComponent<PassthroughCameraAccess>();
            Debug.Log("[CameraFrameProvider] Added PassthroughCameraAccess component to Tracking System.");
        }

        // Configure and start — disable first to avoid
        // "MaxFramerate can only be changed while not running" error
        _passthroughCamera.enabled = false;
        _passthroughCamera.RequestedResolution = new Vector2Int(trackingWidth, trackingHeight);
        _passthroughCamera.MaxFramerate = requestedFPS;
        _passthroughCamera.CameraPosition = PassthroughCameraAccess.CameraPositionType.Right;
        _passthroughCamera.enabled = true;

        // Wait briefly then check if the feature is supported
        yield return new WaitForSeconds(0.5f);

        if (!PassthroughCameraAccess.IsSupported)
        {
            Debug.LogError("[CameraFrameProvider] PassthroughCameraAccess.IsSupported = false. " +
                "The XR_METAX1_passthrough_camera_data extension is not available on this device/build.");
            OnCameraUnavailable?.Invoke();
            yield break;
        }

        Debug.Log("[CameraFrameProvider] PassthroughCameraAccess initialized. " +
            $"Will capture at {trackingWidth}x{trackingHeight} @ {requestedFPS}fps.");
        _initialized = true;
        IsStreaming = true;
#else
        if (!simulateInEditor)
        {
            Debug.LogWarning("[CameraFrameProvider] Camera only on Android. Enable simulateInEditor.");
            OnCameraUnavailable?.Invoke();
        }
#endif
        yield break;
    }

    private void Update()
    {
        if (_permissionDenied || !_initialized) return;

#if UNITY_EDITOR
        if (simulateInEditor)
        {
            UpdateEditorSimulation();
            return;
        }
#elif UNITY_ANDROID
        UpdatePassthroughFrame();
#else
        // Legacy WebCamTexture fallback (standalone / non-Android platforms)
        if (_webCamTexture != null && _webCamTexture.isPlaying
            && (_webCamTexture.didUpdateThisFrame || _webCamTexture.width > 16))
        {
            if (!_loggedFirstFrame)
            {
                Debug.Log($"[CameraFrameProvider] First WebCam frame! " +
                    $"size={_webCamTexture.width}x{_webCamTexture.height}, " +
                    $"didUpdateThisFrame={_webCamTexture.didUpdateThisFrame}");
                _loggedFirstFrame = true;
            }

            FrameTimestamp = Time.realtimeSinceStartup;
            EnsureGPUFrameRT();
            BlitToFrameRT(_webCamTexture);
            FireFrameEvent(_gpuFrameRT);
        }
#endif
    }

    private void OnDestroy()
    {
        StopCamera();
        if (_gpuFrameRT != null) { _gpuFrameRT.Release(); Destroy(_gpuFrameRT); }
        if (_frameTex != null) { Destroy(_frameTex); _frameTex = null; }
    }

    // ── Passthrough Camera Access (Meta MRUK) ───────────────────
    // Uses XR_METAX1_passthrough_camera_data via PassthroughCameraAccess.
    // Replaces the deprecated Camera2Bridge.java.

    private void UpdatePassthroughFrame()
    {
#if UNITY_ANDROID && !UNITY_EDITOR
        if (_passthroughCamera == null) return;

        if (!_intrinsicsPublished && _passthroughCamera.IsPlaying)
        {
            PublishPassthroughIntrinsics();
            _intrinsicsPublished = true;
        }

        if (!_passthroughCamera.IsUpdatedThisFrame) return;

        FrameTimestamp = Time.realtimeSinceStartup;

        // ── Per-frame camera pose (Mirrors Meta sample pattern:
        //     CameraToWorldManager calls GetCameraPose() every frame) ──
        // GetCameraPose() returns the world-space camera pose at the time
        // of the current frame, already accounting for lens position,
        // lens rotation, and camera latency.  We store the lens rotation
        // so GetCameraToWorldMatrix() can apply it when recomposing.
        var camPose = _passthroughCamera.GetCameraPose();
        _lensRotation = camPose.rotation;

        // ── Primary path: GPU texture (avoids GetColors() format quirks) ──
        // Quest 3 passthrough cameras may return GetColors() with 3× the
        // expected pixel count (RGB planar vs interleaved mismatch).
        // GetTexture() provides the correct GPU-native RGBA32 texture directly.
        var gpuTex = _passthroughCamera.GetTexture();
        if (gpuTex != null)
        {
            EnsureGPUFrameRT(gpuTex.width, gpuTex.height);
            BlitToFrameRT(gpuTex);

            // Verify texture dimensions match intrinsics on first frame
            if (!_loggedFirstFrame)
            {
                var scaled = ScaleIntrinsicsToFrame(Intrinsics, gpuTex.width, gpuTex.height);
                // Print fx AND fy: printing cy alone hid a 25%-too-small fy for months,
                // because cy is nearly identical under crop and under (wrong) squash.
                Debug.Log($"[CameraFrameProvider] First passthrough frame via GetTexture(): " +
                    $"tex={gpuTex.width}x{gpuTex.height} " +
                    $"sensor={Intrinsics.width}x{Intrinsics.height} " +
                    $"frameIntrinsics={scaled.width}x{scaled.height} " +
                    $"fx={scaled.fx:F1} (was {Intrinsics.fx:F1}) " +
                    $"fy={scaled.fy:F1} (was {Intrinsics.fy:F1}) " +
                    $"cx={scaled.cx:F1} (was {Intrinsics.cx:F1}) " +
                    $"cy={scaled.cy:F1} (was {Intrinsics.cy:F1})");
                _loggedFirstFrame = true;
            }

            FireFrameEvent(_gpuFrameRT);
            return;
        }

        // ── Fallback: CPU GetColors() path (for older SDKs / edge cases) ──
        var nativeColors = _passthroughCamera.GetColors();
        if (!nativeColors.IsCreated || nativeColors.Length == 0) return;

        var sensorRes = _passthroughCamera.Intrinsics.SensorResolution;
        int w = sensorRes.x;
        int h = sensorRes.y;
        int expectedPixels = w * h;

        if (nativeColors.Length < expectedPixels)
        {
            Debug.LogError($"[CameraFrameProvider] GetColors() returned {nativeColors.Length} entries, " +
                $"but sensor expects {expectedPixels} ({w}×{h}). Skipping frame.");
            return;
        }

        if (nativeColors.Length != expectedPixels && !_dimensionWarningLogged)
        {
            Debug.LogWarning($"[CameraFrameProvider] GetColors() returned {nativeColors.Length} Color32 entries, " +
                $"but sensor is {w}×{h} ({expectedPixels} pixels). Taking the first {expectedPixels} entries " +
                $"(extra data will be ignored). Falling back to GPU path is recommended.");
            _dimensionWarningLogged = true;
        }

        if (!_loggedFirstFrame)
        {
            Debug.Log($"[CameraFrameProvider] First passthrough frame! " +
                $"{w}x{h} via PassthroughCameraAccess.");
            _loggedFirstFrame = true;
        }

        if (_frameTex == null || _frameTex.width != w || _frameTex.height != h)
        {
            if (_frameTex != null) Destroy(_frameTex);
            _frameTex = new Texture2D(w, h, TextureFormat.RGBA32, false);
        }

        EnsureGPUFrameRT();

        if (_frameColorBuffer == null || _frameColorBuffer.Length < expectedPixels)
            _frameColorBuffer = new Color32[expectedPixels];

        nativeColors.GetSubArray(0, expectedPixels).CopyTo(_frameColorBuffer);
        _frameTex.SetPixels32(_frameColorBuffer);
        _frameTex.Apply();
        BlitToFrameRT(_frameTex);
        FireFrameEvent(_gpuFrameRT);
#endif
    }

    private void PublishPassthroughIntrinsics()
    {
        var intrin = _passthroughCamera.Intrinsics;
        int w = intrin.SensorResolution.x;
        int h = intrin.SensorResolution.y;

        float hfov = 2f * Mathf.Atan(w / (2f * intrin.FocalLength.x)) * Mathf.Rad2Deg;

        Intrinsics = new CameraIntrinsics
        {
            fx = intrin.FocalLength.x,
            fy = intrin.FocalLength.y,
            cx = intrin.PrincipalPoint.x,
            cy = intrin.PrincipalPoint.y,
            width = w,
            height = h,
            hfov = hfov
        };

        var camPose = _passthroughCamera.GetCameraPose();
        _lensRotation = camPose.rotation;

        // GetCameraPose() returns a world-space camera pose. Convert it to a
        // head-local offset so that GetCameraToWorldMatrix() can recompose it as
        //   cameraWorld = headWorld + headWorld.rotation * headToCameraOffset
        var headT = ResolveHeadTransform();
        Vector3 headLocalOffset;
        if (headT != null)
        {
            headLocalOffset = Quaternion.Inverse(headT.rotation) * (camPose.position - headT.position);
        }
        else
        {
            headLocalOffset = camPose.position; // fallback (no head transform available)
        }
        headToCameraOffset = headLocalOffset;

        Debug.Log($"[CameraFrameProvider] Passthrough intrinsics: " +
            $"fx={intrin.FocalLength.x:F1} fy={intrin.FocalLength.y:F1} " +
            $"cx={intrin.PrincipalPoint.x:F1} cy={intrin.PrincipalPoint.y:F1} " +
            $"res={w}x{h} hfov={hfov:F1}° " +
            $"worldCam=({camPose.position.x:F3},{camPose.position.y:F3},{camPose.position.z:F3}) " +
            $"headLocal=({headLocalOffset.x:F3},{headLocalOffset.y:F3},{headLocalOffset.z:F3})");

        DumpIntrinsicsToDisk();

        CameraPropertiesChanged?.Invoke(new CameraPropertiesData
        {
            fov = hfov,
            headToCameraOffset = headLocalOffset,
            lensRotation = camPose.rotation,
            intrinsics = Intrinsics
        });
    }

    /// <summary>
    /// Writes the passthrough intrinsics to persistentDataPath once per session.
    ///
    /// These numbers only exist at runtime on the headset, but the synthetic data
    /// generator needs them to build a render frustum that matches this camera exactly
    /// — otherwise off-axis perspective in training renders differs from what the
    /// device actually sees, which is a large part of why tracking degrades when the
    /// arm sits away from the view centre. Pull with:
    ///   adb pull /storage/emulated/0/Android/data/&lt;package&gt;/files/camera_intrinsics.json
    ///
    /// Both the sensor-native intrinsics and the ones mapped to the delivered frame
    /// size are recorded, because RequestedResolution ≠ SensorResolution in practice
    /// and only the frame set matches the pixels the detector receives.
    ///
    /// "intrinsics_model": "crop_v2" marks dumps produced after the 2026-08-19 fy
    /// fix.  Anything without that key (or with the legacy "scaled_to_frame" block)
    /// carries fy scaled anisotropically — 649.2 instead of 865.6 at 1280×960 — and
    /// must not be used to build render frustums or reproject labels.
    /// </summary>
    private void DumpIntrinsicsToDisk()
    {
        if (_intrinsicsDumped) return;
        _intrinsicsDumped = true;

        try
        {
            var scaled = ScaleIntrinsicsToFrame(Intrinsics, trackingWidth, trackingHeight);
            string path = System.IO.Path.Combine(Application.persistentDataPath, "camera_intrinsics.json");

            string json =
                "{\n" +
                "  \"captured_at\": \"" + System.DateTime.UtcNow.ToString("o") + "\",\n" +
                "  \"device\": \"" + SystemInfo.deviceModel + "\",\n" +
                "  \"eye\": \"" + _passthroughCamera.CameraPosition + "\",\n" +
                "  \"intrinsics_model\": \"crop_v2\",\n" +
                "  \"requested_width\": " + trackingWidth + ",\n" +
                "  \"requested_height\": " + trackingHeight + ",\n" +
                "  \"sensor\": {\n" +
                $"    \"fx\": {Intrinsics.fx:F6}, \"fy\": {Intrinsics.fy:F6},\n" +
                $"    \"cx\": {Intrinsics.cx:F6}, \"cy\": {Intrinsics.cy:F6},\n" +
                $"    \"width\": {Intrinsics.width}, \"height\": {Intrinsics.height},\n" +
                $"    \"hfov_deg\": {Intrinsics.hfov:F4}\n" +
                "  },\n" +
                "  \"frame\": {\n" +
                $"    \"fx\": {scaled.fx:F6}, \"fy\": {scaled.fy:F6},\n" +
                $"    \"cx\": {scaled.cx:F6}, \"cy\": {scaled.cy:F6},\n" +
                $"    \"width\": {scaled.width}, \"height\": {scaled.height},\n" +
                $"    \"hfov_deg\": {scaled.hfov:F4}\n" +
                "  }\n" +
                "}\n";

            System.IO.File.WriteAllText(path, json);
            Debug.Log($"[CameraFrameProvider] Wrote camera intrinsics → {path}");
        }
        catch (System.Exception e)
        {
            Debug.LogError($"[CameraFrameProvider] Failed to write camera_intrinsics.json: {e.Message}");
        }
    }

    // ── Camera1 / WebCamTexture (legacy, Editor-only) ───────────

    private void StartCamera()
    {
        var devices = WebCamTexture.devices;
        if (devices.Length == 0)
        {
            Debug.LogWarning("[CameraFrameProvider] No camera devices found.");
            OnCameraUnavailable?.Invoke();
            return;
        }

        _webCamTexture = new WebCamTexture(devices[0].name, trackingWidth, trackingHeight, requestedFPS);
        _webCamTexture.Play();
        UpdateIntrinsics();
        _initialized = true;
    }

    private void StopCamera()
    {
        if (_webCamTexture != null)
        {
            _webCamTexture.Stop();
            Destroy(_webCamTexture);
            _webCamTexture = null;
        }
        IsStreaming = false;
        _initialized = false;
    }

    // ── Intrinsics & Extrinsics ─────────────────────────────────

    private void UpdateIntrinsics()
    {
        int w = _webCamTexture != null ? _webCamTexture.width : trackingWidth;
        int h = _webCamTexture != null ? _webCamTexture.height : trackingHeight;
        float fx = (w * 0.5f) / Mathf.Tan(30f * Mathf.Deg2Rad);
        float hfov = 2f * Mathf.Atan(w / (2f * fx)) * Mathf.Rad2Deg;
        Intrinsics = new CameraIntrinsics
        {
            fx = fx, fy = fx,
            cx = w * 0.5f, cy = h * 0.5f,
            width = w, height = h,
            hfov = hfov
        };
    }

    /// <summary>
    /// Resolves the best available head transform:
    ///   1. Serialized <see cref="headTransform"/> (OVRCameraRig.centerEyeAnchor, etc.)
    ///   2. Auto-detect OVRCameraRig center eye anchor
    ///   3. Fall back to Camera.main
    /// </summary>
    private Transform ResolveHeadTransform()
    {
        if (headTransform != null) return headTransform;
        return Camera.main?.transform;
    }

    /// <summary>
    /// Returns the current head pose (position + rotation) in world space.
    /// Uses OVRPlugin.GetNodePoseStateImmediate() for lowest latency when
    /// available (mirrors Meta sample: CameraToWorldManager), falling back
    /// to the serialized head transform or Camera.main.
    ///
    /// OVRPlugin.GetNodePoseStateImmediate() provides the head pose directly
    /// from the Oculus runtime without Unity's Transform update cycle latency
    /// (~1 frame saved). This is critical for real-time tracking pipelines.
    /// </summary>
    public (Vector3 position, Quaternion rotation) GetHeadPose()
    {
        // Fast path: OVRPlugin immediate head pose (Meta sample pattern)
        // CameraToWorldManager uses OVRPlugin.GetNodePoseStateImmediate(OVRPlugin.Node.Head)
        //     .Pose.ToOVRPose() for lowest-latency head tracking.
        try
        {
            var headPose = OVRPlugin.GetNodePoseStateImmediate(OVRPlugin.Node.Head).Pose.ToOVRPose();
            return (headPose.position, headPose.orientation);
        }
        catch (System.Exception) { /* OVRPlugin not available — fall through */ }

        var head = ResolveHeadTransform();
        if (head == null) return (Vector3.zero, Quaternion.identity);
        return (head.position, head.rotation);
    }

    /// <summary>
    /// Returns the head's forward direction flattened to the horizontal plane (Y = 0),
    /// matching the pattern <c>forward = headPose.forward(); forward.y = 0f</c>
    /// from SplatSample's positionPanelInFrontOfUser.
    /// </summary>
    public Vector3 GetHorizontalForward()
    {
        var (_, rotation) = GetHeadPose();
        Vector3 forward = rotation * Vector3.forward;
        forward.y = 0f;
        return forward.sqrMagnitude > 0.0001f ? forward.normalized : Vector3.forward;
    }

    /// <summary>
    /// Computes a world-space position at a given distance in front of the user's head,
    /// flattened to the horizontal plane.  Mirrors the pattern:
    /// <c>newPosition = headPose.t + forwardNormalized * distance</c>
    /// from SplatSample and MixedRealitySample.
    /// </summary>
    public Vector3 GetPositionInFrontOfHead(float distance)
    {
        var (headPos, _) = GetHeadPose();
        return headPos + GetHorizontalForward() * distance;
    }

    /// <summary>
    /// Returns a world-space Pose at a given distance in front of the user's head,
    /// with the rotation facing back toward the user (view-locked panel pattern
    /// from ViewLockedSystem + SplatSample).
    /// </summary>
    public Pose GetPoseInFrontOfHead(float distance, float yOffset = 0f)
    {
        Vector3 forward = GetHorizontalForward();
        Vector3 pos = GetPositionInFrontOfHead(distance);
        pos.y += yOffset;
        Quaternion lookAtUser = Quaternion.LookRotation(-forward);
        return new Pose(pos, lookAtUser);
    }

    /// <summary>
    /// Converts a 2D pixel coordinate to a normalized 3D ray in camera space.
    /// Mirrors CameraProperties.screenPointToRayInCamera(Vector2):
    ///   direction = normalize( (x - cx) / fx, (h - y - cy) / fy, 1 )
    ///
    /// Used by TrackedObjectSystem to compute world positions for detected objects.
    /// </summary>
    public Vector3 ScreenPointToRayInCamera(Vector2 screenPoint)
    {
        var intrin = Intrinsics;
        return new Vector3(
            (screenPoint.x - intrin.cx) / intrin.fx,
            ((intrin.height - screenPoint.y) - intrin.cy) / intrin.fy,
            1f
        ).normalized;
    }

    /// <summary>
    /// Projects a 2D pixel coordinate onto a view plane at the given distance.
    /// Mirrors CameraProperties.screenPointToPointOnViewPlane(Vector2, Float).
    /// </summary>
    public Vector3 ScreenPointToPointOnViewPlane(Vector2 screenPoint, float viewDistance)
    {
        // Plane at viewDistance forward, facing -Z
        // Ray from camera origin in direction of screenPoint
        Vector3 dir = ScreenPointToRayInCamera(screenPoint);
        float t = viewDistance / dir.z;
        return dir * t;
    }

    /// <summary>
    /// Computes a ray from the camera origin through a screen point in world space.
    /// Combines ScreenPointToRayInCamera with the current head+offset camera pose.
    /// </summary>
    public Ray ScreenPointToWorldRay(Vector2 screenPoint)
    {
        (Vector3 headPos, Quaternion headRot) = GetHeadPose();

        Quaternion camRot = _lensRotation; // already = headWorldRot * lensOffset
        Vector3 camPos = headPos + headRot * headToCameraOffset;

        Vector3 camDir = ScreenPointToRayInCamera(screenPoint);
        Vector3 worldDir = camRot * camDir;

        return new Ray(camPos, worldDir);
    }

    /// <summary>
    /// Applies head-to-camera offset (matching TrackedObjectSystem's
    /// <c>cameraPose = headPose.times(headToCameraOffset)</c> pattern),
    /// then predicts head pose backward by passthroughLatency seconds to
    /// align the captured frame with the camera's position at capture time.
    /// </summary>
    public Matrix4x4 GetCameraToWorldMatrix()
    {
        // Use GetHeadPose() which prefers OVRPlugin.GetNodePoseStateImmediate()
        // for lowest latency (mirrors Meta sample: CameraToWorldManager).
        (Vector3 headPos, Quaternion headRot) = GetHeadPose();

        // Compose head pose with camera offset.
        // _lensRotation already contains the full world-space camera rotation
        // (headWorldRot * lensInHeadOffset) from UpdatePassthroughFrame.
        // Do NOT multiply by headRot — that would double the head rotation.
        Quaternion currentRot = _lensRotation;
        Vector3 currentPos = headPos + headRot * headToCameraOffset;

        float dt = Mathf.Max(Time.deltaTime, 0.001f);

        if (!_headStateValid)
        {
            _lastHeadPos = currentPos;
            _lastHeadRot = currentRot;
            _headLinearVelocity = Vector3.zero;
            _headStateValid = true;
            return Matrix4x4.TRS(currentPos, currentRot, Vector3.one);
        }

        // Angular velocity
        float angleDelta = Quaternion.Angle(_lastHeadRot, currentRot);
        Vector3 angularVelocity = Vector3.zero;
        Quaternion deltaRot = currentRot * Quaternion.Inverse(_lastHeadRot);
        deltaRot.ToAngleAxis(out float angle, out Vector3 axis);
        if (angle > 0f)
            angularVelocity = axis * (angle * Mathf.Deg2Rad / dt);

        // Linear velocity (EMA-smoothed)
        Vector3 instantLinearVel = (currentPos - _lastHeadPos) / dt;
        _headLinearVelocity = Vector3.Lerp(_headLinearVelocity, instantLinearVel, 0.3f);

        // Predict pose BACKWARD to passthrough frame capture time
        float latency = passthroughLatency;
        Quaternion compensatedRot = Quaternion.AngleAxis(
            angularVelocity.magnitude * Mathf.Rad2Deg * latency,
            angularVelocity.normalized) * currentRot;
        Vector3 compensatedPos = currentPos - _headLinearVelocity * latency;

        _lastHeadPos = currentPos;
        _lastHeadRot = currentRot;

        return Matrix4x4.TRS(compensatedPos, compensatedRot, Vector3.one);
    }

    // ── GPU Buffer ──────────────────────────────────────────────

    /// <summary>
    /// Blits into the frame RT and refreshes its mip chain.
    ///
    /// The mips are not decoration: the detector crops a ~650-960 px square out of
    /// this texture and resamples it to 192, and only a mip chain lets that
    /// downsample area-filter instead of point-sampling a 2x2 neighbourhood.
    /// autoGenerateMips is deliberately off — it fires when Unity unbinds the
    /// render target, which is not dependable on GLES/Vulkan.
    /// </summary>
    private void BlitToFrameRT(Texture source)
    {
        Graphics.Blit(source, _gpuFrameRT);
        _gpuFrameRT.GenerateMips();
    }

    private void EnsureGPUFrameRT(int overrideW = 0, int overrideH = 0)
    {
        // Determine dimensions: prefer override, then passthrough camera, then WebCam, then inspector defaults
        int w, h;
        if (overrideW > 0 && overrideH > 0)
        {
            w = overrideW;
            h = overrideH;
        }
        else
#if UNITY_ANDROID && !UNITY_EDITOR
        if (_passthroughCamera != null && _passthroughCamera.IsPlaying)
        {
            // Use sensor resolution (authoritative) not CurrentResolution.
            // CurrentResolution may differ from the actual frame data — the pixel
            // buffer is sized to SensorResolution from Intrinsics.
            var sr = _passthroughCamera.Intrinsics.SensorResolution;
            w = sr.x;
            h = sr.y;
        }
        else
#endif
        if (_webCamTexture != null)
        {
            w = _webCamTexture.width;
            h = _webCamTexture.height;
        }
        else
        {
            w = trackingWidth;
            h = trackingHeight;
        }

        if (w <= 0) w = trackingWidth;
        if (h <= 0) h = trackingHeight;

        if (_gpuFrameRT != null && _gpuFrameRT.width == w && _gpuFrameRT.height == h) return;
        if (_gpuFrameRT != null) { _gpuFrameRT.Release(); Destroy(_gpuFrameRT); }

        // Mip-mapped so the detector's crop→192 downsample can area-filter.
        // The crop is typically ~650-960 px square resampled to 192 (3.4-5x), and a
        // single bilinear tap only ever reads a 2x2 neighbourhood of that footprint,
        // so without mips the model's actual input is aliased while every training
        // crop was resized with a properly supported kernel (PIL BILINEAR in
        // scripts/fine_tune.py). That mismatch is on every real and synthetic sample.
        // Mips are generated explicitly in BlitToFrameRT — once per camera frame at
        // the 10 Hz cap set by requestedFPS, not once per rendered frame.
        // Capture still reads mip 0: CaptureFullFrame's AsyncGPUReadback passes
        // mipIndex 0, so real captures stay full resolution.
        _gpuFrameRT = new RenderTexture(w, h, 0, RenderTextureFormat.ARGB32)
        {
            enableRandomWrite = true,
            useMipMap = true,
            autoGenerateMips = false,   // generated explicitly after each blit
            filterMode = FilterMode.Trilinear,
            wrapMode = TextureWrapMode.Clamp,
            name = "CameraFrameRT"
        };
        _gpuFrameRT.Create();
    }

    // ── Frame Event ─────────────────────────────────────────────

    private void FireFrameEvent(RenderTexture frameRT)
    {
        IsStreaming = true;

        // Scale intrinsics when the delivered frame size differs from the sensor
        // native resolution (e.g. RequestedResolution=1280×960 but SensorResolution=1280×1280).
        // Cache to avoid recomputing every frame.
        int fw = frameRT.width, fh = frameRT.height;
        if (_cachedScaledIntrinsics.width != fw || _cachedScaledIntrinsics.height != fh
            || _cachedScaleW != fw || _cachedScaleH != fh)
        {
            _cachedScaledIntrinsics = ScaleIntrinsicsToFrame(Intrinsics, fw, fh);
            _cachedScaleW = fw;
            _cachedScaleH = fh;
        }

        var data = new CameraFrameData
        {
            FrameTexture = frameRT,
            CameraToWorld = GetCameraToWorldMatrix(),
            Intrinsics = _cachedScaledIntrinsics,
            Timestamp = FrameTimestamp,
            Width = fw,
            Height = fh
        };

        OnNewFrame?.Invoke(data);
    }

    /// <summary>
    /// Maps pinhole intrinsics from sensor-native resolution to the actual
    /// delivered frame.  Required when RequestedResolution ≠ SensorResolution.
    ///
    /// The delivered frame is a CENTRE CROP of the sensor followed by an
    /// ISOTROPIC resample — never an anisotropic squash.  This mirrors
    /// PassthroughCameraAccess.CalcSensorCropRegion() / ViewportPointToLocalRay()
    /// in com.meta.xr.mrutilitykit, which are the authority on how a frame pixel
    /// relates to a sensor pixel:
    ///     sensorPixel = cropOrigin + cropSize * (framePixel / frameSize)
    ///
    /// FIXED 2026-08-19: this used to scale fx/fy by (sx, sy) independently.  At
    /// the shipped 1280×960 request against a 1280×1280 sensor that produced
    /// fy = 865.6 × 0.75 = 649.2 instead of 865.6 — every view ray was tilted 33%
    /// too steeply in the vertical axis, which is exactly the axis the elbow hinge
    /// swings in (measured: up to 11° of hinge bias, plus poisoned hinge-ray
    /// triangulation and a vertically mis-placed projected crop).  It went
    /// unnoticed because cy came out right by coincidence — the crop offset
    /// (638.2 − 160 = 478.2) and the bogus scale (638.2 × 0.75 = 478.65) agree to
    /// 0.45 px when the principal point sits near the sensor centre, and the
    /// first-frame verification log only printed cy.
    /// </summary>
    private static CameraIntrinsics ScaleIntrinsicsToFrame(CameraIntrinsics src, int frameW, int frameH)
    {
        if (src.width <= 0 || src.height <= 0) return src;
        if (frameW == src.width && frameH == src.height) return src;
        if (frameW <= 0 || frameH <= 0) return src;

        // Centre-crop region on the sensor that the frame covers (aspect-preserving,
        // matching CalcSensorCropRegion: the tighter axis is cropped, the other is full).
        float sx = (float)frameW / src.width;
        float sy = (float)frameH / src.height;
        float norm = Mathf.Max(sx, sy);
        float cropW = src.width * (sx / norm);
        float cropH = src.height * (sy / norm);
        float cropX = (src.width - cropW) * 0.5f;
        float cropY = (src.height - cropH) * 0.5f;

        // Single isotropic factor from crop pixels to frame pixels.
        float s = frameW / cropW; // == frameH / cropH by construction

        return new CameraIntrinsics
        {
            fx = src.fx * s,
            fy = src.fy * s,
            cx = (src.cx - cropX) * s,
            cy = (src.cy - cropY) * s,
            width = frameW,
            height = frameH,
            hfov = 2f * Mathf.Atan(frameW / (2f * src.fx * s)) * Mathf.Rad2Deg
        };
    }

    // ── Editor Simulation ───────────────────────────────────────

#if UNITY_EDITOR
    private Texture2D _editorPlaceholder;
    private float _simTime;

    private void InitializeEditorSimulation()
    {
        _editorPlaceholder = new Texture2D(trackingWidth, trackingHeight, TextureFormat.RGBA32, false);
        var px = new Color32[trackingWidth * trackingHeight];
        for (int y = 0; y < trackingHeight; y++)
            for (int x = 0; x < trackingWidth; x++)
            {
                bool white = ((x / 16) + (y / 16)) % 2 == 0;
                px[y * trackingWidth + x] = white
                    ? new Color32(240, 240, 240, 255)
                    : new Color32(20, 20, 20, 255);
            }
        _editorPlaceholder.SetPixels32(px);
        _editorPlaceholder.Apply();

        float fx = (trackingWidth * 0.5f) / Mathf.Tan(30f * Mathf.Deg2Rad);
        float hfov = 2f * Mathf.Atan(trackingWidth / (2f * fx)) * Mathf.Rad2Deg;
        Intrinsics = new CameraIntrinsics
        {
            fx = fx, fy = fx,
            cx = trackingWidth * 0.5f, cy = trackingHeight * 0.5f,
            width = trackingWidth, height = trackingHeight,
            hfov = hfov
        };
        _initialized = true;
        _simTime = 0f;
    }

    private void UpdateEditorSimulation()
    {
        _simTime += Time.deltaTime;
        FrameTimestamp = Time.realtimeSinceStartup;

        EnsureGPUFrameRT();
        BlitToFrameRT(_editorPlaceholder);
        FireFrameEvent(_gpuFrameRT);
    }
#endif
}

// ── Data Structures ─────────────────────────────────────────────

[Serializable]
public struct CameraIntrinsics
{
    public float fx;
    public float fy;
    public float cx;
    public float cy;
    public int width;
    public int height;
    /// <summary>Horizontal field of view in degrees, computed from fx and image width.</summary>
    public float hfov;
}

/// <summary>
/// Camera properties data passed when the passthrough camera is initialized.
/// Mirrors the Kotlin CameraProperties model from the Meta Spatial SDK:
///   focalLength → intrinsics.fx/fy
///   principalPoint → intrinsics.cx/cy
///   resolution → intrinsics.width/height
///   fov → horizontal FOV in degrees
///   headToCameraOffset → LENS_POSE_TRANSLATION (meters)
///   lensRotation → LENS_POSE_ROTATION (quaternion)
/// </summary>
[Serializable]
public struct CameraPropertiesData
{
    public float fov;
    public Vector3 headToCameraOffset;
    public Quaternion lensRotation;
    public CameraIntrinsics intrinsics;
}

public struct CameraFrameData
{
    public RenderTexture FrameTexture;
    public Matrix4x4 CameraToWorld;
    public CameraIntrinsics Intrinsics;
    public float Timestamp;
    public int Width;
    public int Height;
}
