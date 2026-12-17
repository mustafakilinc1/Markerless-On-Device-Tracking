// ──────────────────────────────────────────────────────────────
// AnchorPinController.cs
// Listens for the right controller's A button (primaryButton)
// to toggle pin/unpin on all spatial anchor markers.
//
// When pinned:  markers cannot be grabbed or moved.
// When unpinned: markers can be grabbed and repositioned.
// ──────────────────────────────────────────────────────────────

using UnityEngine;
using UnityEngine.InputSystem;

/// <summary>
/// Attach to any always-active GameObject. Reads the right
/// controller's primary button (A on Quest) to toggle the
/// pin state of every anchor marker via
/// <see cref="SpatialAnchorManager"/>.
/// </summary>
public class AnchorPinController : MonoBehaviour
{
    [Header("References")]
    [Tooltip("The SpatialAnchorManager that owns the corner markers.\n" +
             "Auto-finds the singleton if left empty.")]
    public SpatialAnchorManager anchorManager;

    private const string PrefsAnchorsLocked = "MRTrainer.Calibration.AnchorsLocked";

    private InputAction _pinAction;
    private bool _isPinned;

    void Awake()
    {
        // Programmatically create the action so it never depends on inspector serialization.
        _pinAction = new InputAction("PinToggle", InputActionType.Button,
            "<XRController>{RightHand}/primaryButton");
    }

    void OnEnable()
    {
        _pinAction.performed += OnPinPressed;
        _pinAction.Enable();
    }

    void OnDisable()
    {
        _pinAction.performed -= OnPinPressed;
        _pinAction.Disable();
    }

    void Start()
    {
        if (anchorManager == null)
            anchorManager = SpatialAnchorManager.Instance;

        _isPinned = PlayerPrefs.GetInt(PrefsAnchorsLocked, 0) == 1;
            
        if (anchorManager != null)
            anchorManager.SetAllMarkersPinned(_isPinned);
    }

    private void OnPinPressed(InputAction.CallbackContext ctx)
    {
        // The vision sweep calibration owns right-A while it runs (its last press must not pin the anchors).
        if (VisionSweepCalibrator.ClaimsRightPrimary) return;
        if (anchorManager == null)
            anchorManager = SpatialAnchorManager.Instance;

        if (anchorManager == null)
        {
            Debug.LogWarning("[AnchorPinController] No SpatialAnchorManager found.");
            return;
        }

        _isPinned = !_isPinned;
        anchorManager.SetAllMarkersPinned(_isPinned);
        PlayerPrefs.SetInt(PrefsAnchorsLocked, _isPinned ? 1 : 0);
        PlayerPrefs.Save();
        Debug.Log($"[AnchorPinController] Markers {(_isPinned ? "PINNED" : "UNPINNED")} and saved to PlayerPrefs.");

        if (_isPinned)
        {
            var calMgr = FindFirstObjectByType<CalibrationUIManager>();
            if (calMgr != null)
            {
                calMgr.SaveCalibration();
            }
            else
            {
                anchorManager.SaveAllAnchors();
                Debug.Log("[AnchorPinController] Programmatically triggered bulk save of spatial anchors.");
            }
        }
    }
}
