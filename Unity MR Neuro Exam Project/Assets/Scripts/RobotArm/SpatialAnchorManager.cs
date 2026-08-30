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
//
// Save pipeline (per‑marker via double‑tap, or bulk):
//   AddComponent<OVRSpatialAnchor> → WhenCreatedAsync →
//   SaveAnchorAsync → PlayerPrefs → SetAnchored(true)
//
// Erase pipeline:
//   EraseAnchorAsync per corner → PlayerPrefs.DeleteKey → Destroy
// ──────────────────────────────────────────────────────────────

using System;
using System.Collections;
using System.Collections.Generic;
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
                _markers[i].DoubleTapped -= OnMarkerDoubleTapped;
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

        if (!_spatialPermissionGranted)
        {
            Debug.LogWarning("[SpatialAnchorManager] Spatial-data permission was not granted. " +
                "Persistent anchors are unavailable; using fresh movable markers for this session.");
            SpawnFreshMarkers();
            _loadComplete = true;
            yield break;
        }

        // ── Step 2: Read saved UUIDs from PlayerPrefs ────────
        var savedUuids = new List<Guid>();
        for (int i = 0; i < CornerCount; i++)
        {
            string key = $"SavedAnchorUUID_{i}";
            string uuidStr = PlayerPrefs.GetString(key, "");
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
            Debug.Log("[SpatialAnchorManager] No saved anchors. Spawning fresh markers.");
            SpawnFreshMarkers();
            _loadComplete = true;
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
            Debug.LogWarning($"[SpatialAnchorManager] LoadUnboundAnchorsAsync failed or returned 0 anchors. Status: {loadResult.Status}");
            SpawnFreshMarkers();
            _loadComplete = true;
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

            // Instantiate marker at the anchor's pose
            var markerGo = Instantiate(markerPrefab, anchorPose.position, anchorPose.rotation);
            markerGo.name = $"AnchorMarker_Corner{cornerIdx}";
            markerGo.SetActive(_markersVisible);

            // Add OVRSpatialAnchor and bind the unbound anchor to it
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
            marker.DoubleTapped += OnMarkerDoubleTapped;

            _markers[cornerIdx] = marker;
            _anchors[cornerIdx] = anchorComponent;

            Debug.Log($"[SpatialAnchorManager] ✓ Corner {cornerIdx} bound at {anchorPose.position}");
        }

        // Spawn fresh markers for any corners that weren't restored
        for (int i = 0; i < CornerCount; i++)
        {
            if (_markers[i] == null)
            {
                Debug.Log($"[SpatialAnchorManager] Corner {i} not restored; spawning fresh marker.");
                SpawnSingleFreshMarker(i);
            }
        }

        _loadComplete = true;
        Debug.Log("[SpatialAnchorManager] ── Load pipeline finished ──");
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
        go.SetActive(_markersVisible);

        var marker = go.GetComponent<AnchorMarker>();
        if (marker != null)
        {
            marker.SetCornerIndex(cornerIdx);
            marker.SetPinned(_markersPinned);
            marker.DoubleTapped += OnMarkerDoubleTapped;
            _markers[cornerIdx] = marker;
            Debug.Log($"[SpatialAnchorManager] Fresh marker for corner {cornerIdx} at {pos}");
        }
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

        // Erase old anchor if one existed at this corner
        if (_anchors[cornerIdx] != null)
        {
            var eraseTask = _anchors[cornerIdx].EraseAnchorAsync();
            while (!eraseTask.IsCompleted) yield return null;
            Debug.Log($"[SpatialAnchorManager]   Old anchor erased: {eraseTask.GetResult().Success}");
            Destroy(_anchors[cornerIdx]);
            _anchors[cornerIdx] = null;
            yield return null; // Wait for the component to be fully destroyed by Unity
        }

        // For safety, destroy any existing OVRSpatialAnchor component on the marker
        var existingAnchor = marker.gameObject.GetComponent<OVRSpatialAnchor>();
        if (existingAnchor != null)
        {
            Destroy(existingAnchor);
            yield return null; // Wait for it to be fully destroyed by Unity
        }

        // Create new spatial anchor
        var anchor = marker.gameObject.AddComponent<OVRSpatialAnchor>();

        // Wait for creation
        float timeout = 5f;
        float start = Time.unscaledTime;
        while (!anchor.Created && (Time.unscaledTime - start) < timeout)
            yield return null;

        if (!anchor.Created)
        {
            Debug.LogError($"[SpatialAnchorManager] Anchor creation timed out for corner {cornerIdx}.");
            Destroy(anchor);
            Finish(false, $"Corner {cornerIdx} anchor creation timed out.");
            yield break;
        }

        // Wait for localization too, not just creation. An anchor that exists but is not
        // yet localized is a known source of confusing SaveAnchorAsync statuses. This is
        // best-effort: a timeout still proceeds to the save, so behaviour only improves.
        float locStart = Time.unscaledTime;
        while (!anchor.Localized && (Time.unscaledTime - locStart) < timeout)
            yield return null;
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
        if (!saveResult.Success)
        {
            // The 2026-08-29 session hit FailurePermissionInsufficient on all 4 corners
            // while USE_SCENE was granted (the save cleared its own permission early-out),
            // and the manifest declares both permissions. Print everything the status
            // could plausibly depend on so one more session settles which it is, instead
            // of guessing between a permission and a localization cause.
            Debug.LogError($"[SpatialAnchorManager] SaveAnchorAsync failed for corner {cornerIdx}. " +
                $"Status: {saveResult.Status} | {DescribePermissions()} | " +
                $"created={anchor.Created} localized={anchor.Localized} " +
                $"localizeWait={localizeWaitMs:F0}ms");
            Destroy(anchor);
            Finish(false, $"Corner {cornerIdx}: {saveResult.Status}");
            yield break;
        }

        // Persist UUID to PlayerPrefs
        _anchors[cornerIdx] = anchor;
        _savedUuids[cornerIdx] = anchor.Uuid.ToString();
        PlayerPrefs.SetString($"SavedAnchorUUID_{cornerIdx}", _savedUuids[cornerIdx]);
        PlayerPrefs.Save();

        marker.SetAnchored(true);
        Debug.Log($"[SpatialAnchorManager] ✓ Corner {cornerIdx} saved. UUID: {_savedUuids[cornerIdx]}");
        Finish(true, string.Empty);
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

        if (!_spatialPermissionGranted)
        {
            const string detail = "Spatial-data permission is not granted.";
            Debug.LogError($"[SpatialAnchorManager] {detail}");
            onComplete?.Invoke(new AnchorSaveSummary(requested, 0, detail));
            yield break;
        }

        int succeeded = 0;
        string failureDetail = string.Empty;
        for (int i = 0; i < CornerCount; i++)
        {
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
        // 1. Erase from device storage FIRST (while references are alive)
        for (int i = 0; i < CornerCount; i++)
        {
            if (_anchors[i] != null)
            {
                // v201: EraseAnchorAsync() → OVRTask<OVRResult<OVRAnchor.EraseResult>>
                var eraseTask = _anchors[i].EraseAnchorAsync();
                while (!eraseTask.IsCompleted) yield return null;
                Debug.Log($"[SpatialAnchorManager]   Corner {i} erase: {eraseTask.GetResult().Success}");
            }
        }

        // 2. Destroy markers, clear state
        for (int i = 0; i < CornerCount; i++)
        {
            if (_markers[i] != null)
            {
                _markers[i].DoubleTapped -= OnMarkerDoubleTapped;
                Destroy(_markers[i].gameObject);
            }
            _markers[i] = null;
            _anchors[i] = null;
            _savedUuids[i] = "";
            PlayerPrefs.DeleteKey($"SavedAnchorUUID_{i}");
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

    /// <summary>Shows or hides all marker visuals.</summary>
    public void SetMarkersVisible(bool visible)
    {
        _markersVisible = visible;
        for (int i = 0; i < CornerCount; i++)
        {
            if (_markers[i] != null)
                _markers[i].gameObject.SetActive(visible);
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
