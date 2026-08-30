// ──────────────────────────────────────────────────────────────
// CalibrationToggleManager.cs
// Toggles the calibration UI panels and spatial anchor markers
// on/off via a single button on the CalibrationDone canvas.
//
// Flow:
//   State A (calibrating — initial):
//     BLECanvas + CalibrationCanvas + anchor markers visible.
//     Button text = "Calibration Done!"
//
//   State B (done):
//     BLECanvas + CalibrationCanvas + anchor markers hidden.
//     Button text = "Calibrate"
// ──────────────────────────────────────────────────────────────

using UnityEngine;
using UnityEngine.UI;
using UnityEngine.InputSystem;
using TMPro;

/// <summary>
/// Attach to the CalibrationDone canvas. Wires the toggle
/// button to show/hide the BLE and Calibration panels plus
/// the spatial anchor markers.
/// </summary>
public class CalibrationToggleManager : MonoBehaviour
{
    [Header("Canvases to Toggle")]
    [Tooltip("The BLE connection canvas.")]
    public GameObject bleCanvas;

    [Tooltip("The calibration sliders canvas.")]
    public GameObject calibrationCanvas;

    [Tooltip("The arm local offset calibration canvas.")]
    public GameObject armCanvas;

    [Tooltip("The tracking offset / elbow angle canvas.")]
    public GameObject trackingOffsetCanvas;

    [Header("Spatial Anchors")]
    [Tooltip("The SpatialAnchorManager that owns the corner markers.")]
    public SpatialAnchorManager anchorManager;

    [Header("Toggle Button")]
    [Tooltip("The button that triggers the toggle.")]
    public Button toggleButton;

    [Tooltip("The TMP_Text on the toggle button.")]
    public TMP_Text toggleButtonText;

    [Header("Label Text")]
    [Tooltip("Text shown when in calibrating state (panels visible).")]
    public string calibratingLabel = "Calibration Done!";

    [Tooltip("Text shown when calibration is done (panels hidden).")]
    public string doneLabel = "Calibrate";

    // true = calibrating (panels visible), false = done (panels hidden)
    [Header("State")]
    public bool isCalibrating = false;

    private InputAction _toggleAction;


    void Awake()
    {
        // Programmatically create the action so it never depends on inspector serialization.
        // Matches AnchorPinController.cs pattern.
        _toggleAction = new InputAction("CalibrationToggle", InputActionType.Button,
            "<XRController>{RightHand}/secondaryButton");
    }

    void OnEnable()
    {
        _toggleAction.performed += OnTogglePerformed;
        _toggleAction.Enable();
    }

    void OnDisable()
    {
        _toggleAction.performed -= OnTogglePerformed;
        _toggleAction.Disable();
    }

    void Start()
    {
        if (toggleButton != null)
            toggleButton.onClick.AddListener(OnToggleClicked);

        if (anchorManager == null)
            anchorManager = SpatialAnchorManager.Instance;

        // Check if the user locked the anchors in the previous session.
        // If they locked them, do not show spatial anchors when the app starts (start hidden).
        // Otherwise, show them so they can calibrate.
        bool anchorsLocked = PlayerPrefs.GetInt("MRTrainer.Calibration.AnchorsLocked", 0) == 1;
        isCalibrating = !anchorsLocked;
        SetState(isCalibrating);
    }

    private void OnTogglePerformed(InputAction.CallbackContext ctx)
    {
        OnToggleClicked();
        Debug.Log("[CalibrationToggleManager] Toggle triggered by Right Controller B button (Secondary)");
    }

    void OnDestroy()
    {
        if (toggleButton != null)
            toggleButton.onClick.RemoveListener(OnToggleClicked);
    }

    private void OnToggleClicked()
    {
        isCalibrating = !isCalibrating;
        SetState(isCalibrating);

        // Auto-save calibration when transitioning from calibrating -> done (panels hidden)
        if (!isCalibrating)
        {
            var calMgr = FindFirstObjectByType<CalibrationUIManager>();
            if (calMgr != null)
            {
                calMgr.SaveCalibration();
                Debug.Log("[CalibrationToggleManager] Requested calibration offset and spatial-anchor save.");
            }
            else if (anchorManager != null)
            {
                anchorManager.SaveAllAnchors();
                Debug.Log("[CalibrationToggleManager] Requested spatial-anchor save (no CalibrationUIManager found).");
            }
        }
    }


    private void SetState(bool calibrating)
    {
        // Show/hide canvases
        if (bleCanvas != null)
            bleCanvas.SetActive(calibrating);

        if (calibrationCanvas != null)
            calibrationCanvas.SetActive(calibrating);

        if (armCanvas != null)
            armCanvas.SetActive(calibrating);

        if (trackingOffsetCanvas != null)
            trackingOffsetCanvas.SetActive(calibrating);

        // Show/hide anchor markers
        if (anchorManager != null)
            anchorManager.SetMarkersVisible(calibrating);

        // Update button text
        if (toggleButtonText != null)
            toggleButtonText.text = calibrating ? calibratingLabel : doneLabel;
    }
}
