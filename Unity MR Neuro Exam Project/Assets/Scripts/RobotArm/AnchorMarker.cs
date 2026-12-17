// ──────────────────────────────────────────────────────────────
// AnchorMarker.cs
// Runtime helper for the four corner markers used to define the
// robot base via Meta Spatial Anchors.
//
// Each marker is a small grabbable cube that the user drags to
// a physical corner of the robot's static base using XRI
// controller rays (NearFarInteractor), then "double-taps"
// (two quick trigger pulls) to lock it in place as a spatial
// anchor.
//
// Interaction is via XRI XRGrabInteractable so both near-grab
// and far-ray-grab from Meta Quest controllers work.
// ──────────────────────────────────────────────────────────────

using System;
using UnityEngine;
using UnityEngine.XR.Interaction.Toolkit;
using UnityEngine.XR.Interaction.Toolkit.Interactables;
using UnityEngine.XR.Interaction.Toolkit.Interactors;
using TMPro;

/// <summary>
/// Attached to each of the four corner anchor markers.
/// Detects a quick select-select ("double-tap") gesture via the
/// XRI <see cref="XRGrabInteractable"/> select events, and
/// reports it to the <see cref="SpatialAnchorManager"/> for saving.
/// </summary>
[RequireComponent(typeof(XRGrabInteractable))]
public class AnchorMarker : MonoBehaviour
{
    // ── Identity ────────────────────────────────────────────────

    [Header("Identity")]
    [Tooltip(
        "Logical corner index 0..3.\n" +
        "  0 = Front-Left   1 = Front-Right\n" +
        "  3 = Back-Left    2 = Back-Right\n" +
        "These define the robot base's local axes:\n" +
        "  forward = midpoint(0,1) − midpoint(2,3)")]
    [Range(0, 3)] public int cornerIndex;

    [Tooltip("Optional TextMeshPro label that displays the corner index to the user.")]
    public TMP_Text label;

    // ── Visual Feedback ─────────────────────────────────────────

    [Header("Visual Feedback")]
    [Tooltip("Optional renderer whose material colour changes when the marker is anchored.")]
    public Renderer markerRenderer;

    [ColorUsage(false)] public Color colorUnplaced = new Color(1f, 0.85f, 0.2f);
    [ColorUsage(false)] public Color colorAnchored = new Color(0.2f, 0.85f, 0.3f);
    [ColorUsage(false)] public Color colorPinned   = new Color(0.2f, 0.5f, 0.85f);

    // ── Double-Tap Tuning ───────────────────────────────────────

    [Header("Double-Tap Detection")]
    [Tooltip("A select-and-release shorter than this counts as a tap (seconds).")]
    public float maxTapDuration = 0.30f;

    [Tooltip("Two taps must occur within this window to count as a double-tap (seconds).")]
    public float doubleTapWindow = 0.60f;

    // ── Diagnostics ─────────────────────────────────────────────

    [Header("Diagnostics")]
    [Tooltip("Once per second, while the controller ray is aimed at this marker from outside the " +
             "near-grab region but nothing is hovering it, log what the ray actually hits first. " +
             "Turn off once far-grab is confirmed working on device.")]
    public bool logFarRayBlockers;

    // ── State ───────────────────────────────────────────────────

    /// <summary>True after this marker has been bound to a spatial anchor.</summary>
    public bool IsAnchored { get; private set; }

    /// <summary>True when the marker is pinned (cannot be grabbed/moved).</summary>
    public bool IsPinned { get; private set; }

    /// <summary>
    /// False while calibration is "done" and the marker is hidden. A hidden marker stays
    /// ACTIVE — see <see cref="SetVisible"/> for why.
    /// </summary>
    public bool IsVisible { get; private set; } = true;

    /// <summary>True while a controller is holding (selecting) the marker.</summary>
    public bool IsHeld => _grabInteractable != null && _grabInteractable.isSelected;

    /// <summary>Raised when the user double-taps an unanchored marker.</summary>
    public event Action<AnchorMarker> DoubleTapped;

    /// <summary>Raised when an unpinned marker is let go, i.e. its placement may have changed.</summary>
    public event Action<AnchorMarker> Released;

    private XRGrabInteractable _grabInteractable;
    private float _selectStart   = -1f;
    private float _lastTapTime   = -10f;
    
    private Material _instancedMaterial;
    private static readonly int kBaseColor = Shader.PropertyToID("_BaseColor");

    // ── Lifecycle ───────────────────────────────────────────────

    void Awake()
    {
        _grabInteractable = GetComponent<XRGrabInteractable>();
        
        if (_grabInteractable != null)
        {
            // Auto-assign Interaction Manager if missing (common in dynamically spawned objects)
            if (_grabInteractable.interactionManager == null)
            {
                _grabInteractable.interactionManager = UnityEngine.Object.FindFirstObjectByType<XRInteractionManager>();
                if (_grabInteractable.interactionManager != null)
                    Debug.Log($"[AnchorMarker] Auto-assigned Interaction Manager to {name}");
            }

            // Register EVERY collider and force them non-trigger (the far cone
            // cast skips triggers, and only registered colliders are resolved
            // back to this interactable). Adding just GetComponent<Collider>()
            // here is a trap: it leaves the list non-empty, so
            // XRBaseInteractable.Awake skips its own GetComponentsInChildren
            // population and any other collider is silently never registered.
            foreach (var c in GetComponentsInChildren<Collider>(true))
            {
                c.isTrigger = false;
                if (!_grabInteractable.colliders.Contains(c))
                    _grabInteractable.colliders.Add(c);
            }

            // Disable SnapToColliderVolume as it can cause issues if no InteractionColliderVolume is present
            _grabInteractable.snapToColliderVolume = false;

            // Force MovementType to Instantaneous for reliable kinematic grab
            _grabInteractable.movementType = XRBaseInteractable.MovementType.Instantaneous;

            _grabInteractable.selectEntered.AddListener(OnSelectEntered);
            _grabInteractable.selectExited.AddListener(OnSelectExited);
            _grabInteractable.hoverEntered.AddListener(OnHoverEnteredDiag);
            _grabInteractable.hoverExited.AddListener(OnHoverExitedDiag);
        }

        if (markerRenderer == null)
            markerRenderer = GetComponentInChildren<Renderer>();

        RefreshLabel();
        RefreshColor();
    }

    void OnDestroy()
    {
        if (_grabInteractable != null)
        {
            _grabInteractable.selectEntered.RemoveListener(OnSelectEntered);
            _grabInteractable.selectExited.RemoveListener(OnSelectExited);
            _grabInteractable.hoverEntered.RemoveListener(OnHoverEnteredDiag);
            _grabInteractable.hoverExited.RemoveListener(OnHoverExitedDiag);
        }
    }

    // ── XRI Select Events (replaces Meta IPointable) ────────────

    // The double-tap these detect is the "save/anchor this corner" gesture
    // (SpatialAnchorManager.OnMarkerDoubleTapped), so it is only meaningful on
    // an un-anchored marker. Anchored markers are still selectable now, but
    // their taps are intentionally ignored here.
    // ══════════════════════════════════════════════════════════════
    // ── Grab diagnostics (temporary) ───────────────────────────────
    // Answers, in order: does the ray reach the marker (HOVER), does a
    // grab start (SELECT), what state is the interactable actually in at
    // grab time, and does the transform then move (DRAG/RELEASE).
    // ══════════════════════════════════════════════════════════════

    private Vector3 _diagGrabStartPos;
    private Vector3 _diagInteractorStartPos;
    private bool _diagDragging;
    private int _diagDragFrames;

    private float DiagDist(IXRInteractor interactor)
    {
        var t = interactor.GetAttachTransform(_grabInteractable);
        return t == null ? -1f : Vector3.Distance(t.position, transform.position);
    }

    private void OnHoverEnteredDiag(HoverEnterEventArgs args)
    {
        Debug.Log($"[AnchorMarker] HOVER-ENTER corner={cornerIndex} " +
                  $"by={args.interactorObject.transform.name} " +
                  $"dist={DiagDist(args.interactorObject):F2}m " +
                  $"anchored={IsAnchored} pinned={IsPinned} " +
                  $"interactableEnabled={_grabInteractable.enabled}");
    }

    private void OnHoverExitedDiag(HoverExitEventArgs args)
    {
        Debug.Log($"[AnchorMarker] HOVER-EXIT  corner={cornerIndex} " +
                  $"by={args.interactorObject.transform.name}");
    }

    private void OnSelectEntered(SelectEnterEventArgs args)
    {
        var rbDiag = GetComponent<Rigidbody>();
        Debug.Log($"[AnchorMarker] SELECT-ENTER corner={cornerIndex} " +
                  $"by={args.interactorObject.transform.name} " +
                  $"dist={DiagDist(args.interactorObject):F2}m " +
                  $"anchored={IsAnchored} pinned={IsPinned} " +
                  $"trackPos={_grabInteractable.trackPosition} " +
                  $"trackRot={_grabInteractable.trackRotation} " +
                  $"move={_grabInteractable.movementType} " +
                  $"dynAttach={_grabInteractable.useDynamicAttach} " +
                  $"farMode={_grabInteractable.farAttachMode} " +
                  $"kinematic={(rbDiag != null ? rbDiag.isKinematic.ToString() : "no-rb")} " +
                  $"pos={transform.position}");

        _diagGrabStartPos = transform.position;
        _diagInteractorStartPos = args.interactorObject.transform.position;
        _diagDragging = true;
        _diagDragFrames = 0;

        // Any select on an unpinned marker may become a drag, and an attached
        // OVRSpatialAnchor rewrites the transform every Update — it would fight
        // the grab. So drop the anchor (saved or session) for the duration of
        // the select; OnSelectExited puts a session anchor back. Pinned markers
        // are deliberately excluded — pinning exists to prevent exactly this.
        // The saved UUID is left in storage until a replacement save succeeds.
        if (!IsPinned)
            ReleaseAnchorForDrag();

        if (IsAnchored) return;
        _selectStart = Time.unscaledTime;
    }

    /// <summary>
    /// Drops the OS-level spatial anchor so the marker can be dragged again.
    /// Re-anchor with the double-tap gesture or Save once it is back in place.
    /// </summary>
    private void ReleaseAnchorForDrag()
    {
        var anchor = GetComponent<OVRSpatialAnchor>();
        if (anchor != null)
        {
            // Disable first so its Update stops fighting the grab this frame;
            // Destroy is deferred to end of frame.
            anchor.enabled = false;
            Destroy(anchor);
        }

        IsAnchored = false;
        SetGrabTracking(true);
        RefreshColor();
    }

    /// <summary>
    /// World-locks the marker for the rest of the session by giving it an
    /// (unsaved) OVRSpatialAnchor. Without one the marker lives in Unity world
    /// coordinates, and those move relative to the room whenever the headset
    /// recenters — e.g. after it is taken off and put back on. Saving later
    /// persists this same anchor. No-op if an anchor is already attached.
    /// </summary>
    public void EnsureSessionAnchor()
    {
        if (GetComponent<OVRSpatialAnchor>() != null) return;
        gameObject.AddComponent<OVRSpatialAnchor>();
    }

    /// <summary>
    /// While held, reports whether the marker's transform is actually moving and
    /// whether the interactor is moving. If the interactor moves but the marker
    /// does not, the grab is attached but not tracking.
    /// </summary>
    void Update()
    {
        if (_grabInteractable == null) return;

        ProbeFarRay();

        if (!_diagDragging) return;

        _diagDragFrames++;
        if (_diagDragFrames % 20 != 0) return;

        var interactor = _grabInteractable.interactorsSelecting.Count > 0
            ? _grabInteractable.interactorsSelecting[0] : null;

        // Log the interactor's OWN transform (the controller pose). The attach
        // transform is useless here: with useDynamicAttach the attach is created
        // on the interactable, so comparing it against the marker measured the
        // marker against itself and always read 0.000m.
        Vector3 ctrlPos = interactor != null ? interactor.transform.position : Vector3.zero;
        Vector3 attachPos = Vector3.zero;
        if (interactor != null)
        {
            var at = interactor.GetAttachTransform(_grabInteractable);
            if (at != null) attachPos = at.position;
        }

        Debug.Log($"[AnchorMarker] DRAG corner={cornerIndex} f={_diagDragFrames} " +
                  $"markerMoved={Vector3.Distance(transform.position, _diagGrabStartPos):F3}m " +
                  $"ctrlMoved={Vector3.Distance(ctrlPos, _diagInteractorStartPos):F3}m " +
                  $"ctrl={ctrlPos} attach={attachPos} " +
                  $"trackPos={_grabInteractable.trackPosition} " +
                  $"ieEnabled={_grabInteractable.enabled} " +
                  $"selecting={_grabInteractable.interactorsSelecting.Count} " +
                  $"pos={transform.position}");
    }

    // ══════════════════════════════════════════════════════════════
    // ── Far-ray probe (temporary) ─────────────────────────────────
    // Answers the one question the hover logs cannot: when the ray is aimed at
    // this marker but no hover fires, what does the ray hit FIRST? XRI's cone
    // cast treats the first non-interactable collider it hits as an obstruction
    // and rejects everything past it, so one stray collider in front of a
    // marker makes it unselectable at range while near-grab keeps working.
    // Remove once far-grab is confirmed on device.
    // ══════════════════════════════════════════════════════════════

    private NearFarInteractor[] _diagInteractors;
    private float _nextFarProbeTime;

    private void ProbeFarRay()
    {
        if (!logFarRayBlockers || Time.unscaledTime < _nextFarProbeTime) return;
        _nextFarProbeTime = Time.unscaledTime + 1f;

        if (_grabInteractable.isHovered || _grabInteractable.isSelected) return;

        if (_diagInteractors == null || _diagInteractors.Length == 0)
        {
            _diagInteractors = FindObjectsByType<NearFarInteractor>(
                FindObjectsInactive.Exclude, FindObjectsSortMode.None);
            if (_diagInteractors.Length == 0) return;
        }

        foreach (var interactor in _diagInteractors)
        {
            if (interactor == null || !interactor.isActiveAndEnabled) continue;

            Transform origin = interactor.transform;
            Vector3 toMarker = transform.position - origin.position;
            float dist = toMarker.magnitude;

            // Only report when the user is genuinely pointing at this marker
            // from outside the near region — that is the failing case.
            if (dist < 0.3f) continue;
            if (Vector3.Angle(origin.forward, toMarker) > 5f) continue;

            string firstHit = Physics.Raycast(origin.position, origin.forward, out var hit, dist + 0.5f)
                ? $"{hit.collider.name} layer={hit.collider.gameObject.layer} at {hit.distance:F2}m"
                : "nothing";

            Debug.Log($"[AnchorMarker] FAR-PROBE corner={cornerIndex} " +
                      $"aimedBy={interactor.name} dist={dist:F2}m " +
                      $"firstHit={firstHit} " +
                      $"farCasting={interactor.enableFarCasting} " +
                      $"interactorLayers={interactor.interactionLayers.value} " +
                      $"markerLayers={_grabInteractable.interactionLayers.value} " +
                      $"mgr={(_grabInteractable.interactionManager ? _grabInteractable.interactionManager.name : "NULL")}");
        }
    }

    private void OnSelectExited(SelectExitEventArgs args)
    {
        if (_diagDragging)
        {
            _diagDragging = false;
            Debug.Log($"[AnchorMarker] SELECT-EXIT corner={cornerIndex} " +
                      $"frames={_diagDragFrames} " +
                      $"totalMoved={Vector3.Distance(transform.position, _diagGrabStartPos):F3}m " +
                      $"anchored={IsAnchored} pinned={IsPinned}");
        }

        // Re-lock the marker to the room where it was released (see OnSelectEntered).
        if (!IsPinned)
        {
            EnsureSessionAnchor();
            Released?.Invoke(this);
        }

        if (IsAnchored) return;
        if (_selectStart < 0f) return;

        float held = Time.unscaledTime - _selectStart;
        _selectStart = -1f;

        if (held > maxTapDuration)
        {
            // Long hold = drag, not a tap. Reset double-tap timing.
            _lastTapTime = -10f;
            return;
        }

        float since = Time.unscaledTime - _lastTapTime;
        if (since <= doubleTapWindow)
        {
            _lastTapTime = -10f;
            DoubleTapped?.Invoke(this);
        }
        else
        {
            _lastTapTime = Time.unscaledTime;
        }
    }

    // ── Public API (called by SpatialAnchorManager) ─────────────

    /// <summary>
    /// Moves the marker from code (ArmLandmarkAligner). Drops its anchor first, because
    /// an attached OVRSpatialAnchor rewrites the transform every Update. The caller
    /// re-locks it with <see cref="EnsureSessionAnchor"/> on a later frame, after the
    /// dropped component has actually been destroyed.
    /// </summary>
    public void MoveTo(Vector3 position, Quaternion rotation)
    {
        ReleaseAnchorForDrag();
        SetPinned(IsPinned);   // ReleaseAnchorForDrag re-enables dragging; keep a pinned marker pinned
        transform.SetPositionAndRotation(position, rotation);
        var rb = GetComponent<Rigidbody>();
        if (rb != null) { rb.position = position; rb.rotation = rotation; }
    }

    /// <summary>Marks this object as locked to a spatial anchor and stops it being dragged.</summary>
    public void SetAnchored(bool anchored)
    {
        IsAnchored = anchored;

        // Keep the marker fully grabbable even while anchored.
        //
        // Two earlier attempts failed here. Disabling the interactable made
        // anchored markers unselectable entirely. Freezing them instead via
        // trackPosition/trackRotation did not work either: XRI captures the
        // attach pose inside Grab(), and selectEntered fires *after* that, so a
        // marker frozen at grab time never initialises its attach and will not
        // follow even once tracking is re-enabled mid-select. That is the
        // "snaps to the controller but will not move" behaviour.
        //
        // Anchored markers are therefore grabbed like any other object, and
        // grabbing one releases its anchor (see OnSelectEntered) — you cannot
        // move something and still keep its saved anchor.
        SetGrabTracking(true);

        var rb = GetComponent<Rigidbody>();
        if (rb != null) rb.isKinematic = true;

        RefreshColor();
    }

    /// <summary>
    /// Keeps the interactable selectable while optionally freezing it in place.
    /// </summary>
    private void SetGrabTracking(bool canDrag)
    {
        if (_grabInteractable == null) return;
        _grabInteractable.enabled = IsVisible;
        _grabInteractable.trackPosition = canDrag;
        _grabInteractable.trackRotation = canDrag;
    }

    /// <summary>Pins or unpins this marker (prevents/allows grabbing).</summary>
    public void SetPinned(bool pinned)
    {
        IsPinned = pinned;

        // Unpinning only makes the marker grabbable; it keeps its anchor. The
        // anchor is dropped when the marker is actually grabbed (OnSelectEntered).
        // Dropping it here used to leave every marker un-world-locked after an
        // unpin, so the next headset recenter dragged them all with the head.

        // Pinning is the one state that genuinely blocks dragging. Being
        // anchored no longer does — grabbing an anchored marker releases it.
        SetGrabTracking(!pinned);

        RefreshColor();
    }

    /// <summary>
    /// Shows or hides the marker WITHOUT deactivating its GameObject.
    ///
    /// The OVRSpatialAnchor on this object moves the transform to the anchor's
    /// room pose in its Update(). SetActive(false) stopped that, so hidden
    /// markers froze in Unity world coordinates and slid with the user's head
    /// on the next recenter (headset off/on), taking the robot base with them.
    /// It also made saving a hidden marker time out, because an OVRSpatialAnchor
    /// added to an inactive object never runs Start() and is never created.
    /// </summary>
    public void SetVisible(bool visible)
    {
        IsVisible = visible;

        foreach (var r in GetComponentsInChildren<Renderer>(true))
            r.enabled = visible;
        foreach (var c in GetComponentsInChildren<Canvas>(true))
            c.enabled = visible;
        // Hidden markers must not catch rays aimed at other interactables.
        foreach (var c in GetComponentsInChildren<Collider>(true))
            c.enabled = visible;

        if (_grabInteractable != null)
            _grabInteractable.enabled = visible;
    }

    /// <summary>Updates the corner index and refreshes the on-screen label.</summary>
    public void SetCornerIndex(int idx)
    {
        cornerIndex = Mathf.Clamp(idx, 0, 3);
        RefreshLabel();
    }

    // ── Internals ───────────────────────────────────────────────

    private void RefreshLabel()
    {
        if (label != null)
            label.text = (cornerIndex + 1).ToString();
    }

    private void RefreshColor()
    {
        if (markerRenderer == null) return;
        if (!Application.isPlaying) return;

        Color c = IsAnchored ? colorAnchored
                 : IsPinned  ? colorPinned
                 : colorUnplaced;

        // Create an explicit material instance via constructor rather than
        // relying on .material which can drop shader keywords on Vulkan/Quest.
        if (_instancedMaterial == null)
        {
            _instancedMaterial = new Material(markerRenderer.sharedMaterial);
            markerRenderer.material = _instancedMaterial;
        }
        _instancedMaterial.SetColor(kBaseColor, c);
    }
}
