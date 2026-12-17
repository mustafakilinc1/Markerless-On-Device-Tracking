using UnityEngine;
using UnityEngine.XR.Interaction.Toolkit;
using UnityEngine.XR.Interaction.Toolkit.Interactables;
using UnityEngine.XR.Interaction.Toolkit.Interactors;

/// <summary>
/// Attach to a panel's Drag Handle to move and rotate the panel with any XRI interactor:
/// controller or hand, near (grab the handle) or far (point the ray at it and pinch/trigger).
///
/// The panel is carried rigidly by the interactor's attach point, relative to the pose both
/// had when the grab started. Earlier versions summed per-frame deltas and rotated the panel
/// about its own pivot, so turning the wrist spun the panel in place instead of swinging it
/// around the hand, and rounding drift accumulated over a long drag.
/// </summary>
[RequireComponent(typeof(XRSimpleInteractable))]
public class CanvasDragHandler : MonoBehaviour
{
    [Header("Settings")]
    [Tooltip("The actual window to move/rotate. Defaults to the grandparent (CalibrationCanvas).")]
    public Transform targetTransform;

    [Tooltip("Max distance from world origin before movement is blocked (safety).")]
    public float safetyMaxDistance = 50f;

    [Tooltip("If true, canvas rotation also follows the controller/hand rotation.")]
    public bool applyRotation = true;

    [Tooltip("Only follow yaw (turn about world up), so the panel never tilts or rolls with " +
             "the wrist. Strongly recommended for hand tracking.")]
    public bool keepUpright = true;

    [Tooltip("0 = follow exactly; higher = steadier but laggier. Hides hand-tracking jitter.")]
    [Range(0f, 0.95f)] public float smoothing = 0.5f;

    private XRSimpleInteractable _interactable;
    private IXRSelectInteractor _activeInteractor;
    private Vector3 _startAttachPos;
    private Quaternion _startAttachRot;
    private Vector3 _startTargetPos;
    private Quaternion _startTargetRot;

    void Awake()
    {
        _interactable = GetComponent<XRSimpleInteractable>();
    }

    void Start()
    {
        // Default target: two levels up (DragHandle → Panel → CalibrationCanvas)
        if (targetTransform == null && transform.parent != null)
            targetTransform = transform.parent.parent ?? transform.parent;

        _interactable.selectEntered.AddListener(OnSelectEntered);
        _interactable.selectExited.AddListener(OnSelectExited);
    }

    void OnDestroy()
    {
        if (_interactable == null) return;
        _interactable.selectEntered.RemoveListener(OnSelectEntered);
        _interactable.selectExited.RemoveListener(OnSelectExited);
    }

    private void OnSelectEntered(SelectEnterEventArgs args)
    {
        if (_activeInteractor != null || targetTransform == null) return; // first hand wins
        _activeInteractor = args.interactorObject;
        var attachT = _activeInteractor.GetAttachTransform(_interactable);
        _startAttachPos = attachT.position;
        _startAttachRot = attachT.rotation;
        _startTargetPos = targetTransform.position;
        _startTargetRot = targetTransform.rotation;
    }

    private void OnSelectExited(SelectExitEventArgs args)
    {
        if (args.interactorObject == _activeInteractor)
            _activeInteractor = null;
    }

    void Update()
    {
        if (_activeInteractor == null || targetTransform == null) return;

        var attachT = _activeInteractor.GetAttachTransform(_interactable);
        if (attachT == null) return;

        Quaternion deltaRot = Quaternion.identity;
        if (applyRotation)
        {
            deltaRot = attachT.rotation * Quaternion.Inverse(_startAttachRot);
            if (keepUpright) deltaRot = YawOnly(deltaRot);
        }

        // Rigid carry: the grab point's offset to the panel turns with the hand.
        Vector3 desiredPos = attachT.position + deltaRot * (_startTargetPos - _startAttachPos);
        Quaternion desiredRot = deltaRot * _startTargetRot;

        if (desiredPos.magnitude >= safetyMaxDistance)
        {
            Debug.LogWarning($"[CanvasDragHandler] Blocked: proposed position {desiredPos} exceeded safety distance.");
            return;
        }

        // Frame-rate independent exponential smoothing.
        float t = smoothing <= 0f ? 1f : 1f - Mathf.Pow(smoothing, Time.deltaTime * 30f);
        targetTransform.SetPositionAndRotation(
            Vector3.Lerp(targetTransform.position, desiredPos, t),
            Quaternion.Slerp(targetTransform.rotation, desiredRot, t));
    }

    static Quaternion YawOnly(Quaternion q)
    {
        Vector3 fwd = q * Vector3.forward;
        fwd.y = 0f;
        if (fwd.sqrMagnitude < 1e-6f) return Quaternion.identity; // pointing straight up/down
        return Quaternion.LookRotation(fwd, Vector3.up); // pure yaw, also for 180° turns
    }
}
