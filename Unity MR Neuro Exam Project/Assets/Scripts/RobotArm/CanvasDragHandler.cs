using UnityEngine;
using UnityEngine.XR.Interaction.Toolkit;
using UnityEngine.XR.Interaction.Toolkit.Interactables;
using UnityEngine.XR.Interaction.Toolkit.Interactors;

/// <summary>
/// Attach to the Drag Handle to move and rotate the CalibrationCanvas via controller lasers.
/// Uses XRSimpleInteractable (no automatic object movement) and applies pure deltas.
/// </summary>
[RequireComponent(typeof(XRSimpleInteractable))]
public class CanvasDragHandler : MonoBehaviour
{
    [Header("Settings")]
    [Tooltip("The actual window to move/rotate. Defaults to the grandparent (CalibrationCanvas).")]
    public Transform targetTransform;

    [Tooltip("Max distance from world origin before movement is blocked (safety).")]
    public float safetyMaxDistance = 50f;

    [Tooltip("If true, canvas rotation also follows the controller rotation delta.")]
    public bool applyRotation = true;

    private XRSimpleInteractable _interactable;
    private IXRSelectInteractor _activeInteractor;
    private Vector3 _lastInteractorWorldPos;
    private Quaternion _lastInteractorWorldRot;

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
        _activeInteractor = args.interactorObject;
        var attachT = _activeInteractor.GetAttachTransform(_interactable);
        _lastInteractorWorldPos = attachT.position;
        _lastInteractorWorldRot = attachT.rotation;
    }

    private void OnSelectExited(SelectExitEventArgs args)
    {
        _activeInteractor = null;
    }

    void Update()
    {
        if (_activeInteractor == null || targetTransform == null) return;

        var attachT = _activeInteractor.GetAttachTransform(_interactable);
        Vector3 currentPos = attachT.position;
        Quaternion currentRot = attachT.rotation;

        // ── Position delta ─────────────────────────────────────────
        Vector3 delta = currentPos - _lastInteractorWorldPos;
        if (delta.sqrMagnitude > 0f)
        {
            Vector3 proposed = targetTransform.position + delta;
            if (proposed.magnitude < safetyMaxDistance)
                targetTransform.position = proposed;
            else
                Debug.LogWarning($"[CanvasDragHandler] Blocked: proposed position {proposed} exceeded safety distance.");
        }

        // ── Rotation delta ─────────────────────────────────────────
        if (applyRotation)
        {
            // Compute the rotation change since last frame
            Quaternion deltaRot = currentRot * Quaternion.Inverse(_lastInteractorWorldRot);

            // Apply the delta rotation around the canvas's own pivot (world-space)
            // Rotate the direction from pivot to its current position, then re-apply
            targetTransform.rotation = deltaRot * targetTransform.rotation;
        }

        _lastInteractorWorldPos = currentPos;
        _lastInteractorWorldRot = currentRot;
    }
}
