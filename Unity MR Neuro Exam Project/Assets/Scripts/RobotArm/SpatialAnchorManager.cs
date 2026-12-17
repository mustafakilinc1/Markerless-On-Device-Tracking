// ──────────────────────────────────────────────────────────────
// SpatialAnchorManager.cs
// Manages four corner markers and their OVR Spatial Anchors for
// defining and persisting the robot base coordinate system.
//
// Architecture (4‑corner fixed array):
//   Index 0 = Front‑Left    Index 1 = Front‑Right
//   Index 3 = Back‑Left     Index 2 = Back‑Right
//
// Load pipeline on Start:
//   1. Wait for initialTrackingWait seconds
//   2. Load via OVRSpatialAnchor.LoadUnboundAnchorsAsync (batch)
//   3. For each unbound anchor:
//      a. LocalizeAsync with retry + exponential backoff
//      b. Instantiate marker prefab, add OVRSpatialAnchor, BindTo
//      c. Assign cornerIndex, set anchored state, wire DoubleTapped
//   4. Every corner still missing is restored from its pose relative
//      to the Guardian boundary (stage) origin, else spawned fresh
//
// Boundary-relative poses: the platform refuses to persist anchors for
//   this package (ERROR_PACKAGE_UNTRUSTED — no registered Meta App ID),
//   so each corner's pose relative to the stage origin is also stored in
//   PlayerPrefs on every save and on every release. The stage origin does
//   not move across app restarts, recenters or reboots.
//
// Session world-lock: every marker not being dragged carries an
//   OVRSpatialAnchor (loaded, or an unsaved session anchor), and
//   markers are hidden without being deactivated, so they stay fixed
//   in the room across recenters (headset off/on).
//
// Save pipeline (per‑marker via double‑tap, or bulk):
//   reuse session OVRSpatialAnchor → wait Created/Localized →
//   SaveAnchorAsync → PlayerPrefs → erase the superseded saved anchor
//   (by UUID) → store boundary-relative pose → SetAnchored(true).
//   If the platform save fails, the boundary-relative pose alone counts
//   as saved and any older platform anchor for the corner is erased.
//
// Erase pipeline:
//   EraseAnchorsAsync(saved UUIDs) → PlayerPrefs.DeleteKey → Destroy
// ──────────────────────────────────────────────────────────────

using System;
using System.Collections;
using System.Collections.Generic;
using System.Globalization;
using UnityEngine;
#if UNITY_ANDROID && !UNITY_EDITOR
using UnityEngine.Android;
#endif

public class SpatialAnchorManager : MonoBehaviour
{
    // ── Singleton ────────────────────────────────────────────────
    public static SpatialAnchorManager Instance { get; private set; }

    // ── Constants ────────────────────────────────────────────────
    private const int   CornerCount        = 4;
    private const int   MaxLocalizeRetries = 5;
    private const float RetryBaseDelay     = 2.0f;
    private const float DefaultTrackingWait = 3.0f;
    private const string SpatialDataPermission = "com.oculus.permission.USE_SCENE";
    // USE_ANCHOR_API was declared in the manifest but never requested at runtime. On
    // 2026-08-29 SaveAnchorAsync returned FailurePermissionInsufficient for all four
    // corners even though USE_SCENE was granted, so request both and report both.
    private const string AnchorApiPermission = "com.oculus.permission.USE_ANCHOR_API";
    private static readonly string[] RequiredSpatialPermissions =
        { SpatialDataPermission, AnchorApiPermission };

    // Virtual robot-base corners in local space (60 cm square, centred at origin).
    // Layout:  0 = Front‑Left, 1 = Front‑Right, 2 = Back‑Right, 3 = Back‑Left.
    private static readonly Vector3[] _virtualCorners =
    {
        new Vector3(-0.3f, 0f,  0.3f),  // FL
        new Vector3( 0.3f, 0f,  0.3f),  // FR
        new Vector3( 0.3f, 0f, -0.3f),  // BR
        new Vector3(-0.3f, 0f, -0.3f)   // BL
    };

    // ── Prefab & Inspector ──────────────────────────────────────
    [Header("Prefab")]
    [Tooltip("AnchorMarker prefab instantiated for each corner.")]
    public GameObject markerPrefab;

    [Header("Timing")]
    [Tooltip("Seconds to wait after Start before loading anchors (allows tracking to stabilise).")]
    public float initialTrackingWait = DefaultTrackingWait;

    // ── Corner‑Indexed State ────────────────────────────────────
    // Index 0 = FL, 1 = FR, 2 = BR, 3 = BL
    private readonly AnchorMarker[]     _markers    = new AnchorMarker[CornerCount];
    private readonly OVRSpatialAnchor[] _anchors    = new OVRSpatialAnchor[CornerCount];
    private readonly string[]           _savedUuids = new string[CornerCount];
    private readonly bool[]             _isSavingCorner = new bool[CornerCount];

    // ── Status ──────────────────────────────────────────────────
    private bool _loadComplete;
    private bool _markersVisible = true;
    private bool _markersPinned = false;
    private bool _spatialPermissionGranted = true;

    public readonly struct AnchorSaveSummary
    {
        public int Requested { get; }
        public int Succeeded { get; }
        public int Failed => Requested - Succeeded;
        public bool Success => Failed == 0;
        public string FailureDetail { get; }

        public AnchorSaveSummary(int requested, int succeeded, string failureDetail)
        {
            Requested = requested;
            Succeeded = succeeded;
            FailureDetail = failureDetail ?? string.Empty;
        }
    }

    // ── Kabsch calibration quality ─────────────────────────────
    private float _calibrationQuality = float.MaxValue;

    /// <summary>
    /// Mean residual distance (metres) after Kabsch alignment.
    /// Smaller is better.  float.MaxValue if the pose is not yet computed.
    /// </summary>
    public float calibrationQuality => _calibrationQuality;

    /// <summary>The index of the detected outlier anchor (0..3), or -1 if none.</summary>
    public int outlierCornerIndex { get; private set; } = -1;

    [Header("Kabsch Calibration")]
    [Tooltip("If true, the 6-DOF Kabsch solver is disabled and tracking falls back to centroid + yaw alignment.")]
    public bool disableKabsch = true;

    [Header("Outlier Rejection")]
    [Tooltip("Max per-anchor residual (meters) before marking outlier.")]
    [SerializeField] private float outlierThreshold = 0.04f;
    [Tooltip("Enable RANSAC leave-one-out outlier rejection.")]
    [SerializeField] private bool enableOutlierRejection = true;

    [Header("Editor Simulation (Phase 3 testing)")]
    [Tooltip("When true in the Editor, the anchor manager pretends anchors are valid using a default pose.  No-op on device.")]
    [SerializeField] private bool simulateInEditor = false;
    [Tooltip("Simulated anchor pose position (world space) when simulateInEditor is true.")]
    [SerializeField] private Vector3 simulatedAnchorPos = new Vector3(0f, 0f, 1.5f);

    /// <summary>True when all 4 markers exist (anchored or fresh), or when simulateInEditor is enabled.</summary>
    public bool HasValidPose
    {
        get
        {
#if UNITY_EDITOR
            if (simulateInEditor) return true;
#endif
            if (!_loadComplete) return false;
            for (int i = 0; i < CornerCount; i++)
                if (_markers[i] == null) return false;
            return true;
        }
    }

    // ── Unity Lifecycle ─────────────────────────────────────────

    void Awake()
    {
#if UNITY_ANDROID && !UNITY_EDITOR
        // Saving must remain disabled until the runtime permission callback arrives.
        _spatialPermissionGranted = false;
#endif
        if (Instance == null)
        {
            Instance = this;
        }
        else
        {
            Destroy(gameObject);
            return;
        }

        // Ensure CalibrationToggleManager (and its GameObject) is active so it can run and handle controller input toggling.
        var toggleManagers = Resources.FindObjectsOfTypeAll<CalibrationToggleManager>();
        foreach (var mgr in toggleManagers)
        {
            if (mgr != null && mgr.gameObject != null && mgr.gameObject.scene.name != null)
            {
                if (!mgr.gameObject.activeSelf)
                {
                    mgr.gameObject.SetActive(true);
                    Debug.Log($"[SpatialAnchorManager] Programmatically activated inactive CalibrationToggleManager on {mgr.gameObject.name}");
                }
            }
        }

        AssertAnchorFeatureEnabled();
    }

    /// <summary>
    /// Fail loudly at startup when the OpenXR anchor feature is not enabled for the
    /// platform we are actually running on.
    ///
    /// History: "Meta Quest: Anchors" was enabled for Standalone but disabled for
    /// Android, so every anchor save on device came back
    /// <c>FailurePermissionInsufficient</c> ~30 s after the double-tap while the
    /// Editor saved 4/4 every time. That looked like a manifest/OculusProjectConfig
    /// permission problem for weeks. The capability is knowable at Awake — surface it
    /// there instead of as a late, mislabelled save failure.
    /// </summary>
    private void AssertAnchorFeatureEnabled()
    {
        var settings = UnityEngine.XR.OpenXR.OpenXRSettings.Instance;
        if (settings == null)
        {
            Debug.LogError("[SpatialAnchorManager] OpenXRSettings.Instance is null — the OpenXR " +
                "loader is not configured for this build target. Spatial anchors cannot save.");
            return;
        }

        var anchorFeature = settings.GetFeature<UnityEngine.XR.OpenXR.Features.Meta.ARAnchorFeature>();
        if (anchorFeature == null || !anchorFeature.enabled)
        {
            Debug.LogError("[SpatialAnchorManager] OpenXR feature 'Meta Quest: Anchors' " +
                $"(ARAnchorFeature) is {(anchorFeature == null ? "MISSING" : "DISABLED")} for the " +
                "running platform. Anchor saves WILL fail with FailurePermissionInsufficient — " +
                "this is a build-settings problem, not a runtime permission problem. Fix in " +
                "Project Settings → XR Plug-in Management → OpenXR → Android → 'Meta Quest: Anchors'.");
            return;
        }

        Debug.Log("[SpatialAnchorManager] OpenXR anchor feature enabled — anchor persistence available.");
    }

    void Start()
    {
        bool anchorsLocked = PlayerPrefs.GetInt("MRTrainer.Calibration.AnchorsLocked", 0) == 1;
        _markersVisible = !anchorsLocked;
        _markersPinned = anchorsLocked;

        StartCoroutine(LoadAndLocalizeCoroutine());
    }

    void OnDestroy()
    {
        if (Instance == this)
            Instance = null;

        for (int i = 0; i < CornerCount; i++)
        {
            if (_markers[i] != null)
                UnregisterMarker(_markers[i]);
        }
    }

    // ═══════════════════════════════════════════════════════════
    //  LOAD PIPELINE
    // ═══════════════════════════════════════════════════════════

    private IEnumerator LoadAndLocalizeCoroutine()
    {
        Debug.Log("[SpatialAnchorManager] ── Load pipeline started ──");

        yield return EnsureSpatialPermissionCoroutine();

        // ── Step 1: Initial tracking wait ────────────────────
        float wait = Mathf.Max(0f, initialTrackingWait);
        Debug.Log($"[SpatialAnchorManager] Step 1/3 – Waiting {wait:F1}s for tracking…");
        yield return new WaitForSeconds(wait);

        if (_spatialPermissionGranted)
        {
            yield return LoadPlatformAnchorsCoroutine();
        }
        else
        {
            Debug.LogWarning("[SpatialAnchorManager] Spatial-data permission was not granted. " +
                "Platform anchors are unavailable; restoring boundary-relative poses only.");
        }

        // ── Step 4: Corners the platform did not restore ─────
        yield return RestoreRemainingCornersCoroutine();

        _loadComplete = true;
        Debug.Log("[SpatialAnchorManager] ── Load pipeline finished ──");
    }

    private IEnumerator LoadPlatformAnchorsCoroutine()
    {
        // ── Step 2: Read saved UUIDs from PlayerPrefs ────────
        var savedUuids = new List<Guid>();
        for (int i = 0; i < CornerCount; i++)
        {
            string key = $"SavedAnchorUUID_{i}";
            string uuidStr = PlayerPrefs.GetString(key, "");

            // The corner was moved after its last platform save, so the boundary-relative
            // record is newer than the anchor. Keep the UUID (erased on the next save) but
            // do not load it.
            if (!string.IsNullOrEmpty(uuidStr)
                && TryReadStagePose(i, out _, out bool stageSaved) && !stageSaved)
            {
                _savedUuids[i] = uuidStr;
                Debug.Log($"[SpatialAnchorManager]   Corner {i} – moved since last save; using boundary-relative pose");
                continue;
            }

            if (!string.IsNullOrEmpty(uuidStr) && Guid.TryParse(uuidStr, out var guid))
            {
                savedUuids.Add(guid);
                _savedUuids[i] = uuidStr;
                Debug.Log($"[SpatialAnchorManager]   Corner {i} → saved UUID {uuidStr}");
            }
            else
            {
                _savedUuids[i] = "";
                Debug.Log($"[SpatialAnchorManager]   Corner {i} – no saved UUID");
            }
        }

        if (savedUuids.Count == 0)
        {
            Debug.Log("[SpatialAnchorManager] No saved platform anchors.");
            yield break;
        }

        // ── Step 3: LoadUnboundAnchorsAsync ──────────────────
        // v201 signature: (IEnumerable<Guid>, List<UnboundAnchor>) → OVRTask<OVRResult<List<UnboundAnchor>, FetchResult>>
        var unboundBuffer = new List<OVRSpatialAnchor.UnboundAnchor>();
        var loadTask = OVRSpatialAnchor.LoadUnboundAnchorsAsync(savedUuids, unboundBuffer);
        while (!loadTask.IsCompleted)
            yield return null;

        var loadResult = loadTask.GetResult();
        if (!loadResult.Success || unboundBuffer.Count == 0)
        {
            // An untrusted package (no registered Meta App ID) fails here with
            // ERROR_PACKAGE_UNTRUSTED in the system log; the boundary-relative poses cover it.
            Debug.LogWarning($"[SpatialAnchorManager] LoadUnboundAnchorsAsync failed or returned 0 anchors. Status: {loadResult.Status}");
            yield break;
        }

        Debug.Log($"[SpatialAnchorManager]   Loaded {unboundBuffer.Count} unbound anchor(s).");

        // ── Step 3b: Map unbound anchors by UUID ─────────────
        var unboundByUuid = new Dictionary<Guid, OVRSpatialAnchor.UnboundAnchor>();
        foreach (var ua in unboundBuffer)
        {
            // UnboundAnchor.Uuid is Guid (non-nullable in v201)
            unboundByUuid[ua.Uuid] = ua;
        }

        // ── Step 3c: Localize + Bind each corner ─────────────
        for (int cornerIdx = 0; cornerIdx < CornerCount; cornerIdx++)
        {
            if (string.IsNullOrEmpty(_savedUuids[cornerIdx]))
                continue;

            if (!Guid.TryParse(_savedUuids[cornerIdx], out var cornerGuid))
                continue;

            if (!unboundByUuid.TryGetValue(cornerGuid, out var unbound))
            {
                Debug.LogWarning($"[SpatialAnchorManager] Corner {cornerIdx} UUID {_savedUuids[cornerIdx]} not in loaded set.");
                continue;
            }

            Debug.Log($"[SpatialAnchorManager] Localising corner {cornerIdx}…");

            // Retry with exponential backoff
            bool localized = false;
            float delay = RetryBaseDelay;
            for (int attempt = 0; attempt < MaxLocalizeRetries; attempt++)
            {
                if (attempt > 0)
                {
                    Debug.Log($"[SpatialAnchorManager]   Retry {attempt}/{MaxLocalizeRetries} after {delay:F1}s…");
                    yield return new WaitForSeconds(delay);
                    delay *= 2f;
                }

                // v201: LocalizeAsync() returns OVRTask<bool>
                var locTask = unbound.LocalizeAsync();
                while (!locTask.IsCompleted)
                    yield return null;

                if (locTask.GetResult())
                {
                    localized = true;
                    Debug.Log($"[SpatialAnchorManager]   Corner {cornerIdx} localised (attempt {attempt + 1}).");
                    break;
                }
            }

            if (!localized)
            {
                Debug.LogWarning($"[SpatialAnchorManager] Corner {cornerIdx} failed to localise after {MaxLocalizeRetries} attempts.");
                continue;
            }

            // Get pose from unbound anchor (TryGetPose is on UnboundAnchor, not OVRSpatialAnchor)
            if (!unbound.TryGetPose(out Pose anchorPose))
            {
                Debug.LogWarning($"[SpatialAnchorManager] Corner {cornerIdx} TryGetPose failed — skipping.");
                continue;
            }

            // Instantiate marker at the anchor's pose. It must stay active even when
            // hidden: the bound OVRSpatialAnchor only tracks the room while it updates.
            var markerGo = Instantiate(markerPrefab, anchorPose.position, anchorPose.rotation);
            markerGo.name = $"AnchorMarker_Corner{cornerIdx}";

            // Add OVRSpatialAnchor and bind the unbound anchor to it (same frame, before
            // its Start() would create a brand-new anchor instead).
            var anchorComponent = markerGo.AddComponent<OVRSpatialAnchor>();
            unbound.BindTo(anchorComponent);

            var marker = markerGo.GetComponent<AnchorMarker>();
            if (marker == null)
            {
                Debug.LogError("[SpatialAnchorManager] markerPrefab missing AnchorMarker component!");
                Destroy(markerGo);
                continue;
            }

            marker.SetCornerIndex(cornerIdx);
            marker.SetAnchored(true);
            marker.SetPinned(_markersPinned);
            marker.SetVisible(_markersVisible);
            RegisterMarker(cornerIdx, marker);
            _anchors[cornerIdx] = anchorComponent;

            Debug.Log($"[SpatialAnchorManager] ✓ Corner {cornerIdx} bound at {anchorPose.position}");
        }
    }

    /// <summary>
    /// Places every corner the platform anchors did not restore: at its stored
    /// boundary-relative pose when there is one, otherwise as a fresh marker.
    /// </summary>
    private IEnumerator RestoreRemainingCornersCoroutine()
    {
        bool anyStored = false;
        for (int i = 0; i < CornerCount; i++)
            if (_markers[i] == null && TryReadStagePose(i, out _, out _))
                anyStored = true;

        // After a headset reboot the boundary can come up after the app does.
        if (anyStored)
        {
            float start = Time.unscaledTime;
            while (!TryGetStageInTrackingSpace(out _) && Time.unscaledTime - start < StageWaitTimeout)
                yield return new WaitForSeconds(0.5f);
        }

        for (int i = 0; i < CornerCount; i++)
        {
            if (_markers[i] != null) continue;

            if (TryRestoreStagePose(i, out Pose pose, out bool saved))
            {
                SpawnRestoredMarker(i, pose, saved);
            }
            else
            {
                if (TryReadStagePose(i, out _, out _))
                    Debug.LogWarning($"[SpatialAnchorManager] Corner {i} has a stored pose but the boundary " +
                        "(stage) origin is unavailable; spawning a fresh marker.");
                else
                    Debug.Log($"[SpatialAnchorManager] Corner {i} not restored; spawning fresh marker.");
                SpawnSingleFreshMarker(i);
            }
        }
    }

    /// <summary>Grant state of every required spatial permission, for log context.</summary>
    private static string DescribePermissions()
    {
#if UNITY_ANDROID && !UNITY_EDITOR
        var parts = new string[RequiredSpatialPermissions.Length];
        for (int i = 0; i < RequiredSpatialPermissions.Length; i++)
        {
            string p = RequiredSpatialPermissions[i];
            string shortName = p.Substring(p.LastIndexOf('.') + 1);
            parts[i] = $"{shortName}={(Permission.HasUserAuthorizedPermission(p) ? "granted" : "DENIED")}";
        }
        return "permissions: " + string.Join(" ", parts);
#else
        return "permissions: n/a (editor)";
#endif
    }

    private IEnumerator EnsureSpatialPermissionCoroutine()
    {
#if UNITY_ANDROID && !UNITY_EDITOR
        // Request every required permission, not just USE_SCENE. Tracked individually so
        // the log can say which one is missing rather than reporting a single bool.
        foreach (string permission in RequiredSpatialPermissions)
        {
            if (Permission.HasUserAuthorizedPermission(permission)) continue;

            bool responseReceived = false;
            var callbacks = new PermissionCallbacks();
            callbacks.PermissionGranted += _ => responseReceived = true;
            callbacks.PermissionDenied  += _ => responseReceived = true;

            Debug.Log($"[SpatialAnchorManager] Requesting spatial permission: {permission}");
            Permission.RequestUserPermission(permission, callbacks);

            float requestStart = Time.realtimeSinceStartup;
            const float PermissionResponseTimeout = 30f;
            while (!responseReceived
                && Time.realtimeSinceStartup - requestStart < PermissionResponseTimeout)
                yield return null;

            if (!responseReceived)
            {
                Debug.LogWarning($"[SpatialAnchorManager] Permission request timed out: {permission}. " +
                    "Normal (install-time) permissions do not raise a dialog, so this is " +
                    "expected for USE_ANCHOR_API on some Horizon OS versions.");
            }
        }

        // USE_SCENE is the one the save path has always gated on; keep that contract so a
        // non-dialog permission cannot newly block saving. The full state is logged either
        // way, which is what makes the FailurePermissionInsufficient cause diagnosable.
        _spatialPermissionGranted = Permission.HasUserAuthorizedPermission(SpatialDataPermission);
        Debug.Log($"[SpatialAnchorManager] {DescribePermissions()} " +
            $"(save gated on USE_SCENE = {_spatialPermissionGranted})");
#else
        _spatialPermissionGranted = true;
        yield break;
#endif
    }

    // ═══════════════════════════════════════════════════════════
    //  MARKER SPAWNING
    // ═══════════════════════════════════════════════════════════

    private void SpawnFreshMarkers()
    {
        for (int i = 0; i < CornerCount; i++)
            SpawnSingleFreshMarker(i);
    }

    private void SpawnSingleFreshMarker(int cornerIdx)
    {
        if (markerPrefab == null)
        {
            Debug.LogError("[SpatialAnchorManager] markerPrefab is null!");
            return;
        }

        // Resolve head reference — tries CameraFrameProvider first (XR rig aware),
        // falls back to Camera.main (mirrors the Meta SDK pattern of resolving
        // the best available head tracking source).
        var frameProvider = FindFirstObjectByType<CameraFrameProvider>();
        Vector3 headPos, headFwd, headRight;

        if (frameProvider != null)
        {
            (headPos, _) = frameProvider.GetHeadPose();
            headFwd = frameProvider.GetHorizontalForward();
            headRight = Vector3.Cross(Vector3.up, headFwd).normalized;
        }
        else
        {
            Transform cam = Camera.main != null ? Camera.main.transform : null;
            headPos = cam != null ? cam.position : Vector3.zero;
            headFwd = cam != null
                ? Vector3.ProjectOnPlane(cam.forward, Vector3.up).normalized
                : Vector3.forward;
            headRight = cam != null
                ? Vector3.ProjectOnPlane(cam.right, Vector3.up).normalized
                : Vector3.right;
        }

        // 60cm square, 1.5m in front
        float halfSize = 0.3f;
        float fwdDist = 1.5f;

        // 0=FL, 1=FR, 2=BR, 3=BL
        float xSign = (cornerIdx == 0 || cornerIdx == 3) ? -1f : 1f;
        float zSign = (cornerIdx == 0 || cornerIdx == 1) ? 1f : -1f;

        Vector3 pos = headPos
                    + headFwd   * (fwdDist + zSign * halfSize)
                    + headRight * (xSign * halfSize);

        var go = Instantiate(markerPrefab, pos, Quaternion.identity);
        go.name = $"AnchorMarker_Corner{cornerIdx}";

        var marker = go.GetComponent<AnchorMarker>();
        if (marker != null)
        {
            marker.SetCornerIndex(cornerIdx);
            marker.SetPinned(_markersPinned);
            marker.SetVisible(_markersVisible);
            // World-lock it for this session even before it is ever saved.
            marker.EnsureSessionAnchor();
            RegisterMarker(cornerIdx, marker);
            Debug.Log($"[SpatialAnchorManager] Fresh marker for corner {cornerIdx} at {pos}");
        }
    }

    private void SpawnRestoredMarker(int cornerIdx, Pose pose, bool saved)
    {
        if (markerPrefab == null)
        {
            Debug.LogError("[SpatialAnchorManager] markerPrefab is null!");
            return;
        }

        var go = Instantiate(markerPrefab, pose.position, pose.rotation);
        go.name = $"AnchorMarker_Corner{cornerIdx}";

        var marker = go.GetComponent<AnchorMarker>();
        if (marker == null)
        {
            Debug.LogError("[SpatialAnchorManager] markerPrefab missing AnchorMarker component!");
            Destroy(go);
            return;
        }

        marker.SetCornerIndex(cornerIdx);
        marker.SetAnchored(saved);
        marker.SetPinned(_markersPinned);
        marker.SetVisible(_markersVisible);
        marker.EnsureSessionAnchor();
        RegisterMarker(cornerIdx, marker);
        Debug.Log($"[SpatialAnchorManager] ✓ Corner {cornerIdx} restored from boundary-relative pose " +
            $"at {pose.position} (saved={saved})");
    }

    private void RegisterMarker(int cornerIdx, AnchorMarker marker)
    {
        marker.DoubleTapped += OnMarkerDoubleTapped;
        marker.Released += OnMarkerReleased;
        _markers[cornerIdx] = marker;
    }

    private void UnregisterMarker(AnchorMarker marker)
    {
        marker.DoubleTapped -= OnMarkerDoubleTapped;
        marker.Released -= OnMarkerReleased;
    }

    // ═══════════════════════════════════════════════════════════
    //  BOUNDARY-RELATIVE POSES
    //  Platform anchor persistence is refused for a package that is not
    //  registered with a Meta App ID (ERROR_PACKAGE_UNTRUSTED, surfaced as
    //  FailurePermissionInsufficient on save — every device session so far).
    //  The stage (Guardian boundary) origin is fixed in the room across app
    //  launches, recenters and reboots, so a pose stored relative to it can
    //  be put back without any platform storage.
    // ═══════════════════════════════════════════════════════════

    private const string StagePoseKeyPrefix = "SavedCornerStagePose_";
    private const float  StageWaitTimeout   = 10f;

    /// <summary>The stage origin expressed in the current tracking space.</summary>
    private static bool TryGetStageInTrackingSpace(out OVRPose stage)
    {
        stage = OVRPose.identity;
        if (OVRPlugin.GetTrackingOriginType() == OVRPlugin.TrackingOrigin.Stage)
            return true;

        // Returns Posef.identity on failure. A real stage origin never coincides exactly
        // with the floor-level origin, which is wherever the headset was at launch.
        stage = OVRPlugin.GetTrackingTransformRelativePose(OVRPlugin.TrackingOrigin.Stage).ToOVRPose();
        return stage.position != Vector3.zero || stage.orientation != Quaternion.identity;
    }

    /// <summary>
    /// Stores the marker's pose relative to the stage origin. <paramref name="saved"/> is
    /// false for a placement the user has not confirmed with a save yet.
    /// </summary>
    private bool TryStoreStagePose(int cornerIdx, bool saved)
    {
        var marker = _markers[cornerIdx];
        var cam = Camera.main;
        if (marker == null || cam == null || !TryGetStageInTrackingSpace(out var stage))
        {
            Debug.LogWarning($"[SpatialAnchorManager] Corner {cornerIdx}: boundary (stage) origin " +
                "unavailable; boundary-relative pose not stored.");
            return false;
        }

        OVRPose inStage = stage.Inverse() * marker.transform.ToTrackingSpacePose(cam);
        Vector3 p = inStage.position;
        Quaternion q = inStage.orientation;
        PlayerPrefs.SetString(StagePoseKeyPrefix + cornerIdx, string.Format(CultureInfo.InvariantCulture,
            "{0:R},{1:R},{2:R},{3:R},{4:R},{5:R},{6:R},{7}",
            p.x, p.y, p.z, q.x, q.y, q.z, q.w, saved ? 1 : 0));
        PlayerPrefs.Save();
        return true;
    }

    private static bool TryReadStagePose(int cornerIdx, out OVRPose inStage, out bool saved)
    {
        inStage = OVRPose.identity;
        saved = false;

        string[] parts = PlayerPrefs.GetString(StagePoseKeyPrefix + cornerIdx, "").Split(',');
        if (parts.Length != 8) return false;

        var v = new float[7];
        for (int i = 0; i < v.Length; i++)
            if (!float.TryParse(parts[i], NumberStyles.Float, CultureInfo.InvariantCulture, out v[i]))
                return false;

        inStage.position = new Vector3(v[0], v[1], v[2]);
        inStage.orientation = new Quaternion(v[3], v[4], v[5], v[6]);
        saved = parts[7] == "1";
        return true;
    }

    private static bool TryRestoreStagePose(int cornerIdx, out Pose worldPose, out bool saved)
    {
        worldPose = Pose.identity;
        var cam = Camera.main;
        if (!TryReadStagePose(cornerIdx, out var inStage, out saved)
            || cam == null || !TryGetStageInTrackingSpace(out var stage))
            return false;

        OVRPose world = (stage * inStage).ToWorldSpacePose(cam);
        worldPose = new Pose(world.position, world.orientation);
        return true;
    }

    /// <summary>Remembers where a marker was let go, so a placement survives a restart even unsaved.</summary>
    private void OnMarkerReleased(AnchorMarker marker)
    {
        int idx = marker.cornerIndex;
        if (idx < 0 || idx >= CornerCount || _markers[idx] != marker) return;
        TryStoreStagePose(idx, saved: false);
    }

    // ═══════════════════════════════════════════════════════════
    //  SAVE PIPELINE
    // ═══════════════════════════════════════════════════════════

    private void OnMarkerDoubleTapped(AnchorMarker marker)
    {
        if (marker.IsAnchored)
        {
            Debug.Log($"[SpatialAnchorManager] Corner {marker.cornerIndex} already anchored.");
            return;
        }

        int idx = marker.cornerIndex;
        if (idx < 0 || idx >= CornerCount) return;

        Debug.Log($"[SpatialAnchorManager] Double-tap on corner {idx} – saving…");
        StartCoroutine(SaveSingleAnchorCoroutine(idx, null));
    }

    private IEnumerator SaveSingleAnchorCoroutine(int cornerIdx, Action<bool, string> onComplete)
    {
        if (_isSavingCorner[cornerIdx])
        {
            onComplete?.Invoke(false, $"Corner {cornerIdx} is already being saved.");
            yield break;
        }
        _isSavingCorner[cornerIdx] = true;

        void Finish(bool success, string detail)
        {
            _isSavingCorner[cornerIdx] = false;
            onComplete?.Invoke(success, detail);
        }

        var marker = _markers[cornerIdx];
        if (marker == null)
        {
            Finish(false, $"Corner {cornerIdx} has no marker.");
            yield break;
        }

        // 1. Platform anchor: relocalises against the room map, so it is preferred when
        //    the OS allows it. null = saved.
        string platformFailure = "Spatial-data permission is not granted.";
        if (_spatialPermissionGranted)
            yield return SavePlatformAnchorCoroutine(cornerIdx, marker, failure => platformFailure = failure);

        if (marker == null || marker.IsHeld)
        {
            Finish(false, $"Corner {cornerIdx} was moved while saving.");
            yield break;
        }

        // 2. Boundary-relative pose: written on every save, and the only persistence
        //    when the platform refuses the anchor.
        bool stageStored = TryStoreStagePose(cornerIdx, saved: true);

        if (platformFailure == null)
        {
            marker.SetAnchored(true);
            Finish(true, string.Empty);
        }
        else if (stageStored)
        {
            Debug.LogWarning($"[SpatialAnchorManager] Corner {cornerIdx}: platform anchor not saved " +
                $"({platformFailure}); saved boundary-relative pose instead.");
            // An older platform anchor would otherwise load this corner at its previous place.
            yield return ForgetPlatformAnchorCoroutine(cornerIdx);
            marker.SetAnchored(true);
            Debug.Log($"[SpatialAnchorManager] ✓ Corner {cornerIdx} saved (boundary-relative).");
            Finish(true, string.Empty);
        }
        else
        {
            Finish(false, $"Corner {cornerIdx}: {platformFailure}; boundary fallback unavailable.");
        }
    }

    /// <summary>Erases this corner's saved platform anchor, if any, and drops its UUID.</summary>
    private IEnumerator ForgetPlatformAnchorCoroutine(int cornerIdx)
    {
        string uuid = _savedUuids[cornerIdx];
        _savedUuids[cornerIdx] = "";
        _anchors[cornerIdx] = null;
        PlayerPrefs.DeleteKey($"SavedAnchorUUID_{cornerIdx}");
        PlayerPrefs.Save();

        if (string.IsNullOrEmpty(uuid) || !Guid.TryParse(uuid, out var guid)) yield break;
        var eraseTask = OVRSpatialAnchor.EraseAnchorsAsync(Array.Empty<OVRSpatialAnchor>(), new[] { guid });
        while (!eraseTask.IsCompleted) yield return null;
        Debug.Log($"[SpatialAnchorManager]   Stale platform anchor {uuid} erased: {eraseTask.GetResult().Success}");
    }

    /// <summary>
    /// Persists the marker's OVRSpatialAnchor with the platform. Reports null on success,
    /// otherwise the reason it failed.
    /// </summary>
    private IEnumerator SavePlatformAnchorCoroutine(int cornerIdx, AnchorMarker marker, Action<string> onDone)
    {
        // Persist the marker's session anchor (see AnchorMarker.EnsureSessionAnchor) rather
        // than replacing it: the marker has been world-locked by it since it was released,
        // so re-creating one would only open a window in which a recenter could move it.
        // The previously saved anchor for this corner (if any) is erased only after this
        // save succeeds, so a failed save never loses the last good calibration.
        var anchor = marker.GetComponent<OVRSpatialAnchor>();
        if (anchor == null)
            anchor = marker.gameObject.AddComponent<OVRSpatialAnchor>();

        // Wait for creation. `anchor == null` means it destroyed itself (creation failed)
        // or the marker was grabbed mid-save, which drops the anchor.
        float timeout = 5f;
        float start = Time.unscaledTime;
        while (anchor != null && !anchor.Created && (Time.unscaledTime - start) < timeout)
            yield return null;

        if (anchor == null || !anchor.Created)
        {
            Debug.LogError($"[SpatialAnchorManager] Anchor creation failed or timed out for corner {cornerIdx}.");
            onDone($"Corner {cornerIdx} anchor creation failed.");
            yield break;
        }

        // Wait for localization too, not just creation. An anchor that exists but is not
        // yet localized is a known source of confusing SaveAnchorAsync statuses. This is
        // best-effort: a timeout still proceeds to the save, so behaviour only improves.
        float locStart = Time.unscaledTime;
        while (anchor != null && !anchor.Localized && (Time.unscaledTime - locStart) < timeout)
            yield return null;
        if (anchor == null)
        {
            onDone($"Corner {cornerIdx} was moved while saving.");
            yield break;
        }
        float localizeWaitMs = (Time.unscaledTime - locStart) * 1000f;
        if (!anchor.Localized)
        {
            Debug.LogWarning($"[SpatialAnchorManager] Corner {cornerIdx} anchor not localized " +
                $"after {localizeWaitMs:F0}ms; saving anyway.");
        }

        // Save to persistent storage
        // v201: SaveAnchorAsync() → OVRTask<OVRResult<OVRAnchor.SaveResult>>
        // OVRResult<T> has .Success (bool) — no TryGetValue
        var saveTask = anchor.SaveAnchorAsync();
        while (!saveTask.IsCompleted) yield return null;

        var saveResult = saveTask.GetResult();
        if (anchor == null)
        {
            // Grabbed while the save was in flight — its position is no longer what was saved.
            onDone($"Corner {cornerIdx} was moved while saving.");
            yield break;
        }
        if (!saveResult.Success)
        {
            // Every device session so far (8/29 → 10/24) failed here with
            // FailurePermissionInsufficient although both permissions were granted. The
            // system log names the real cause: the persistence service rejects the package
            // as untrusted (ERROR_PACKAGE_UNTRUSTED, -10035) because it has no registered
            // Meta App ID. The caller falls back to the boundary-relative pose.
            Debug.LogError($"[SpatialAnchorManager] SaveAnchorAsync failed for corner {cornerIdx}. " +
                $"Status: {saveResult.Status} | {DescribePermissions()} | " +
                $"created={anchor.Created} localized={anchor.Localized} " +
                $"localizeWait={localizeWaitMs:F0}ms");
            // Keep the anchor: unsaved, it still world-locks the marker for this session.
            onDone($"Corner {cornerIdx}: {saveResult.Status}");
            yield break;
        }

        // Persist UUID to PlayerPrefs
        string previousUuid = _savedUuids[cornerIdx];
        _anchors[cornerIdx] = anchor;
        _savedUuids[cornerIdx] = anchor.Uuid.ToString();
        PlayerPrefs.SetString($"SavedAnchorUUID_{cornerIdx}", _savedUuids[cornerIdx]);
        PlayerPrefs.Save();

        Debug.Log($"[SpatialAnchorManager] ✓ Corner {cornerIdx} saved. UUID: {_savedUuids[cornerIdx]}");
        onDone(null);

        // Best-effort cleanup of the anchor this save superseded, so moved corners do not
        // leak stale anchors in device storage.
        if (!string.IsNullOrEmpty(previousUuid) && previousUuid != _savedUuids[cornerIdx]
            && Guid.TryParse(previousUuid, out var previousGuid))
        {
            var eraseTask = OVRSpatialAnchor.EraseAnchorsAsync(
                Array.Empty<OVRSpatialAnchor>(), new[] { previousGuid });
            while (!eraseTask.IsCompleted) yield return null;
            Debug.Log($"[SpatialAnchorManager]   Superseded anchor {previousUuid} erased: " +
                $"{eraseTask.GetResult().Success}");
        }
    }

    /// <summary>Bulk save all unanchored markers.</summary>
    public void SaveAllAnchors()
    {
        SaveAllAnchors(null);
    }

    /// <summary>
    /// Bulk save all unanchored markers and report the actual asynchronous result.
    /// Saves run sequentially to avoid overlapping platform anchor requests.
    /// </summary>
    public void SaveAllAnchors(Action<AnchorSaveSummary> onComplete)
    {
        StartCoroutine(SaveAllAnchorsCoroutine(onComplete));
    }

    private IEnumerator SaveAllAnchorsCoroutine(Action<AnchorSaveSummary> onComplete)
    {
        Debug.Log("[SpatialAnchorManager] SaveAllAnchors()");

        int requested = 0;
        for (int i = 0; i < CornerCount; i++)
        {
            if (_markers[i] != null && !_markers[i].IsAnchored)
                requested++;
        }

        // No early-out without spatial permission: SaveSingleAnchorCoroutine skips the
        // platform anchor and still stores the boundary-relative pose.
        int succeeded = 0;
        string failureDetail = string.Empty;
        for (int i = 0; i < CornerCount; i++)
        {
            // Pressing A (pin → save) and then the UI Save button starts two bulk saves.
            // Let the second wait for the first instead of failing with "already being saved".
            bool wasInFlight = _isSavingCorner[i];
            while (_isSavingCorner[i]) yield return null;
            if (wasInFlight && _markers[i] != null && _markers[i].IsAnchored)
            {
                succeeded++;
                continue;
            }

            if (_markers[i] != null && !_markers[i].IsAnchored)
            {
                bool saved = false;
                string detail = string.Empty;
                yield return SaveSingleAnchorCoroutine(i, (success, message) =>
                {
                    saved = success;
                    detail = message;
                });

                if (saved)
                    succeeded++;
                else if (string.IsNullOrEmpty(failureDetail))
                    failureDetail = detail;
            }
        }

        var summary = new AnchorSaveSummary(requested, succeeded, failureDetail);
        Debug.Log(summary.Success
            ? $"[SpatialAnchorManager] Anchor save complete: {summary.Succeeded}/{summary.Requested} saved."
            : $"[SpatialAnchorManager] Anchor save incomplete: {summary.Succeeded}/{summary.Requested} saved. {summary.FailureDetail}");
        onComplete?.Invoke(summary);
    }

    // ═══════════════════════════════════════════════════════════
    //  RESET / ERASE
    // ═══════════════════════════════════════════════════════════

    public void ResetCalibration()
    {
        Debug.Log("[SpatialAnchorManager] ResetCalibration()");
        StartCoroutine(EraseAllAndResetCoroutine());
    }

    private IEnumerator EraseAllAndResetCoroutine()
    {
        // 1. Erase from device storage FIRST. By UUID, because a marker that was grabbed
        //    after loading no longer carries the component that was bound to its saved anchor.
        var savedGuids = new List<Guid>();
        for (int i = 0; i < CornerCount; i++)
        {
            if (!string.IsNullOrEmpty(_savedUuids[i]) && Guid.TryParse(_savedUuids[i], out var g))
                savedGuids.Add(g);
        }
        if (savedGuids.Count > 0)
        {
            var eraseTask = OVRSpatialAnchor.EraseAnchorsAsync(Array.Empty<OVRSpatialAnchor>(), savedGuids);
            while (!eraseTask.IsCompleted) yield return null;
            Debug.Log($"[SpatialAnchorManager]   Erased {savedGuids.Count} saved anchor(s): {eraseTask.GetResult().Success}");
        }

        // 2. Destroy markers, clear state
        for (int i = 0; i < CornerCount; i++)
        {
            if (_markers[i] != null)
            {
                UnregisterMarker(_markers[i]);
                Destroy(_markers[i].gameObject);
            }
            _markers[i] = null;
            _anchors[i] = null;
            _savedUuids[i] = "";
            PlayerPrefs.DeleteKey($"SavedAnchorUUID_{i}");
            PlayerPrefs.DeleteKey(StagePoseKeyPrefix + i);
        }
        PlayerPrefs.DeleteKey("MRTrainer.Calibration.AnchorsLocked");
        PlayerPrefs.Save();

        _loadComplete = false;
        Debug.Log("[SpatialAnchorManager] All anchors erased. Respawning fresh markers.");
        SpawnFreshMarkers();
        _loadComplete = true;
    }

    // ═══════════════════════════════════════════════════════════
    //  PUBLIC API (consumed by other scripts)
    // ═══════════════════════════════════════════════════════════

    /// <summary>
    /// Computes the optimal 6‑DOF robot-base pose via the Kabsch
    /// algorithm using all 4 spatial anchors with RANSAC outlier
    /// rejection.  Falls back to centroid + yaw if fewer than 2
    /// markers are available.
    /// </summary>
    /// <param name="position">[out] Optimal base position (world space).</param>
    /// <param name="rotation">[out] Optimal base rotation (world space).</param>
    /// <returns>True if a valid pose could be computed.</returns>
    public bool GetKabschPose(out Vector3 position, out Quaternion rotation)
    {
        position = Vector3.zero;
        rotation = Quaternion.identity;
        outlierCornerIndex = -1;

#if UNITY_EDITOR
        if (simulateInEditor)
        {
            position = simulatedAnchorPos;
            rotation = Quaternion.identity;
            _calibrationQuality = 0.01f;
            return true;
        }
#endif

        // Gather active target points (tracked anchor positions)
        int count = 0;
        var targetPoints = new Vector4[CornerCount];
        for (int i = 0; i < CornerCount; i++)
        {
            if (_markers[i] != null)
            {
                Vector3 p = _markers[i].transform.position;
                targetPoints[i] = new Vector4(p.x, p.y, p.z, 1f);
                count++;
            }
        }

        if (count < 2)
        {
            _calibrationQuality = float.MaxValue;
            return false;
        }

        if (count == 2 || count == 3 || disableKabsch)
        {
            _calibrationQuality = float.MaxValue;
            position = GetCenterPosition();
            rotation = Quaternion.Euler(0f, GetYawDegrees(), 0f);
            return true;
        }

        Vector3[] sourcePoints = (Vector3[])_virtualCorners.Clone();

        // ── RANSAC Leave-One-Out Outlier Rejection ───────────────────
        if (enableOutlierRejection && count == 4)
        {
            int suspectIndex = -1;
            int suspectCount = 0;

            for (int i = 0; i < CornerCount; i++)
            {
                // Create subsets of 3 points (excluding anchor i)
                Vector3[] subSource = new Vector3[3];
                Vector4[] subTarget = new Vector4[3];
                int subIdx = 0;
                for (int j = 0; j < CornerCount; j++)
                {
                    if (j == i) continue;
                    subSource[subIdx] = sourcePoints[j];
                    subTarget[subIdx] = targetPoints[j];
                    subIdx++;
                }

                // Solve Kabsch for the 3 points
                Matrix4x4 subKabsch = KabschSolver.SolveKabsch(subSource, subTarget, solveRotation: true, solveScale: false);

                // Compute the residual for the left-out anchor i
                Vector3 transformedLeftOut = subKabsch.MultiplyPoint3x4(sourcePoints[i]);
                float residual = (transformedLeftOut - (Vector3)targetPoints[i]).magnitude;

                if (residual > outlierThreshold)
                {
                    suspectIndex = i;
                    suspectCount++;
                }
            }

            if (suspectCount == 1)
            {
                // Exactly one anchor is suspect. Re-solve Kabsch using only the 3 good anchors.
                outlierCornerIndex = suspectIndex;
                Debug.LogWarning($"[SpatialAnchorManager] Outlier detected at corner {suspectIndex}. Calibrating using remaining 3 anchors.");

                Vector3[] finalSource = new Vector3[3];
                Vector4[] finalTarget = new Vector4[3];
                int finalIdx = 0;
                for (int j = 0; j < CornerCount; j++)
                {
                    if (j == suspectIndex) continue;
                    finalSource[finalIdx] = sourcePoints[j];
                    finalTarget[finalIdx] = targetPoints[j];
                    finalIdx++;
                }

                Matrix4x4 kabsch = KabschSolver.SolveKabsch(finalSource, finalTarget, solveRotation: true, solveScale: false);
                position = kabsch.GetPosition();
                rotation = kabsch.rotation;

                _calibrationQuality = KabschSolver.MeanResidualDistance(finalSource, finalTarget, kabsch);
                return true;
            }
            else if (suspectCount > 1)
            {
                Debug.LogWarning($"[SpatialAnchorManager] Multiple anchors suspect ({suspectCount}). Overall anchor reliability is low. Falling back to all 4.");
            }
        }

        // ── Standard 4-point Kabsch (no outlier detected or disabled) ─────
        Matrix4x4 stdKabsch = KabschSolver.SolveKabsch(sourcePoints, targetPoints, solveRotation: true, solveScale: false);
        position = stdKabsch.GetPosition();
        rotation = stdKabsch.rotation;

        _calibrationQuality = KabschSolver.MeanResidualDistance(sourcePoints, targetPoints, stdKabsch);

        return true;
    }

    /// <summary>
    /// Moves all four markers rigidly: each goes to <c>toPivot + rotationDelta·(p − fromPivot)</c>
    /// and turns by <paramref name="rotationDelta"/>, so the base pose moves the same way.
    /// The markers lose their anchors and are re-locked with fresh session anchors one frame
    /// later; their boundary-relative poses are stored unsaved, then
    /// <paramref name="onRelocked"/> runs (e.g. to save). Returns false when the markers are
    /// not all present.
    /// </summary>
    public bool TryApplyRigidCorrection(Vector3 fromPivot, Vector3 toPivot, Quaternion rotationDelta, Action onRelocked)
    {
#if UNITY_EDITOR
        if (simulateInEditor)
        {
            // The simulated pose has no yaw; only its position can follow.
            simulatedAnchorPos = toPivot + rotationDelta * (simulatedAnchorPos - fromPivot);
            onRelocked?.Invoke();
            return true;
        }
#endif
        if (!HasValidPose) return false;
        for (int i = 0; i < CornerCount; i++)
        {
            Transform t = _markers[i].transform;
            _markers[i].MoveTo(toPivot + rotationDelta * (t.position - fromPivot), rotationDelta * t.rotation);
        }
        Debug.Log($"[SpatialAnchorManager] Rigid correction: pivot {fromPivot:F3} -> {toPivot:F3}, " +
                  $"yaw {rotationDelta.eulerAngles.y:F1}°");
        StartCoroutine(RelockAfterMoveCoroutine(onRelocked));
        return true;
    }

    private IEnumerator RelockAfterMoveCoroutine(Action onRelocked)
    {
        yield return null;   // the dropped OVRSpatialAnchor components are destroyed at end of frame
        for (int i = 0; i < CornerCount; i++)
        {
            if (_markers[i] == null) continue;
            _markers[i].EnsureSessionAnchor();
            TryStoreStagePose(i, saved: false);
        }
        onRelocked?.Invoke();
    }

    /// <summary>Center position from all corner markers.</summary>
    public Vector3 GetCenterPosition()
    {
        Vector3 sum = Vector3.zero;
        int count = 0;
        for (int i = 0; i < CornerCount; i++)
        {
            if (_markers[i] != null)
            {
                sum += _markers[i].transform.position;
                count++;
            }
        }
        return count > 0 ? sum / count : Vector3.zero;
    }

    /// <summary>Yaw derived from front edge (corner 0 → 1).</summary>
    public float GetYawDegrees()
    {
        if (_markers[0] == null || _markers[1] == null)
            return 0f;

        Vector3 edge = _markers[1].transform.position - _markers[0].transform.position;
        edge.y = 0f;
        if (edge.sqrMagnitude < 0.0001f)
            return 0f;

        return Mathf.Atan2(edge.x, edge.z) * Mathf.Rad2Deg;
    }

    /// <summary>
    /// Shows or hides all marker visuals. Markers stay active so their spatial
    /// anchors keep tracking the room (see <see cref="AnchorMarker.SetVisible"/>).
    /// </summary>
    public void SetMarkersVisible(bool visible)
    {
        _markersVisible = visible;
        for (int i = 0; i < CornerCount; i++)
        {
            if (_markers[i] != null)
                _markers[i].SetVisible(visible);
        }
    }

    /// <summary>Pins or unpins all markers via AnchorMarker.SetPinned().</summary>
    public void SetAllMarkersPinned(bool pinned)
    {
        _markersPinned = pinned;
        for (int i = 0; i < CornerCount; i++)
        {
            if (_markers[i] != null)
                _markers[i].SetPinned(pinned);
        }
    }
}
