// ──────────────────────────────────────────────────────────────
// CalibrationUIManager.cs
// Runtime sliders to adjust position & rotation offsets on
// RobotBaseTracker.  Mirrors CalibrationPanel.swift &
// ContentView.swift calibration sections.
//
// SETUP (in Unity Editor):
//   1. Create a World-Space Canvas near the robot base.
//   2. Add a Panel → Vertical Layout Group containing:
//        • Header text: "Calibration Offset"
//        • 3 rows for Position (X / Y / Z):
//            Label  |  Slider  |  Value TMP_Text
//        • 3 rows for Rotation (RX / RY / RZ):
//            Label  |  Slider  |  Value TMP_Text
//        • "Reset" Button
//   3. Drag references into this script's Inspector fields.
// ──────────────────────────────────────────────────────────────

using UnityEngine;
using UnityEngine.UI;
using TMPro;

/// <summary>
/// Hooks up six Unity UI <see cref="Slider"/> components (position
/// X/Y/Z + rotation X/Y/Z) to a <see cref="RobotBaseTracker"/>
/// for live calibration at runtime.
/// </summary>
public class CalibrationUIManager : MonoBehaviour
{
    // ── Target ──────────────────────────────────────────────────

    [Header("Target Tracker")]
    [Tooltip("The RobotBaseTracker whose offsets will be adjusted.")]
    public BaseRobotTracker tracker;

    // ── Position Sliders ────────────────────────────────────────

    [Header("Position Sliders (X, Y, Z)")]
    public Slider sliderPosX;
    public Slider sliderPosY;
    public Slider sliderPosZ;

    [Header("Position Value Labels")]
    public TMP_Text labelPosX;
    public TMP_Text labelPosY;
    public TMP_Text labelPosZ;

    // ── Rotation Sliders ────────────────────────────────────────

    [Header("Rotation Sliders (X, Y, Z)")]
    public Slider sliderRotX;
    public Slider sliderRotY;
    public Slider sliderRotZ;

    [Header("Rotation Value Labels")]
    public TMP_Text labelRotX;
    public TMP_Text labelRotY;
    public TMP_Text labelRotZ;

    // ── Ranges ──────────────────────────────────────────────────

    [Header("Slider Ranges")]
    [Tooltip("Position slider range in metres (±).")]
    public float positionRange = 0.5f;

    [Tooltip("Rotation slider range in degrees (±).")]
    public float rotationRange = 180f;

    // ── Buttons ──────────────────────────────────────────────────

    [Header("Controls")]
    [Tooltip("Resets the current position/rotation offsets to zero.")]
    public Button resetPositionButton;

    [Tooltip("Wipes all spatial anchors and persisted calibration data.")]
    public Button resetCalibrationButton;

    [Tooltip("Saves the spatial anchors and calibration offsets so the robot base persists across sessions.")]
    public Button saveButton;

    [Header("Spatial Anchors")]
    [Tooltip("The SpatialAnchorManager that owns the corner markers.")]
    public SpatialAnchorManager anchorManager;

    [Header("Calibration Quality")]
    [Tooltip("Optional TMP_Text that displays the Kabsch mean residual distance.")]
    public TMP_Text qualityLabel;

    // ── Runtime State ───────────────────────────────────────────

    private bool _isUpdating;
    private Vector3 _initialPosOffset;
    private Vector3 _initialRotOffset;

    // ── Persistence Keys ────────────────────────────────────────

    private const string PrefsPosX = "MRTrainer.Calibration.PosX";
    private const string PrefsPosY = "MRTrainer.Calibration.PosY";
    private const string PrefsPosZ = "MRTrainer.Calibration.PosZ";
    private const string PrefsRotX = "MRTrainer.Calibration.RotX";
    private const string PrefsRotY = "MRTrainer.Calibration.RotY";
    private const string PrefsRotZ = "MRTrainer.Calibration.RotZ";
    private const string PrefsSaved = "MRTrainer.Calibration.Saved";

    // ── Lifecycle ───────────────────────────────────────────────

    void Update()
    {
        if (qualityLabel == null) return;

        SpatialAnchorManager mgr = anchorManager != null
            ? anchorManager
            : SpatialAnchorManager.Instance;

        if (mgr == null)
        {
            qualityLabel.text = "—";
            return;
        }

        float q = mgr.calibrationQuality;
        if (q >= float.MaxValue * 0.5f)
            qualityLabel.text = "Quality: —";
        else
            qualityLabel.text = $"Quality: {q * 100f:F1} cm";
    }

    void Start()
    {
        AdaptiveUi.FitButtonLabels(transform);
        AdaptiveUi.FitSliderRows(transform);
        AdaptiveUi.FitPanelHeight(transform.Find("Panel") as RectTransform);

        if (tracker == null)
        {
            Debug.LogError("[Calibration] Tracker not assigned to UI Manager!");
            return;
        }

        // Restore persisted calibration offsets (if any) before capturing initials
        LoadCalibrationOffsets();

        // Capture initial calibration data from the tracker
        _initialPosOffset = tracker.positionOffset;
        _initialRotOffset = tracker.rotationOffset;

        _isUpdating = true;

        // 1. Initialize slider ranges and listeners
        SetupSlider(sliderPosX, -positionRange, positionRange, OnPositionChanged);
        SetupSlider(sliderPosY, -positionRange, positionRange, OnPositionChanged);
        SetupSlider(sliderPosZ, -positionRange, positionRange, OnPositionChanged);

        SetupSlider(sliderRotX, -rotationRange, rotationRange, OnRotationChanged);
        SetupSlider(sliderRotY, -rotationRange, rotationRange, OnRotationChanged);
        SetupSlider(sliderRotZ, -rotationRange, rotationRange, OnRotationChanged);

        // 2. Set sliders to initial values
        if (sliderPosX != null) sliderPosX.value = _initialPosOffset.x;
        if (sliderPosY != null) sliderPosY.value = _initialPosOffset.y;
        if (sliderPosZ != null) sliderPosZ.value = _initialPosOffset.z;

        if (sliderRotX != null) sliderRotX.value = _initialRotOffset.x;
        if (sliderRotY != null) sliderRotY.value = _initialRotOffset.y;
        if (sliderRotZ != null) sliderRotZ.value = _initialRotOffset.z;

        _isUpdating = false;

        if (resetPositionButton != null)
            resetPositionButton.onClick.AddListener(ResetPosition);

        if (resetCalibrationButton != null)
            resetCalibrationButton.onClick.AddListener(ResetCalibration);

        if (saveButton != null)
            saveButton.onClick.AddListener(SaveCalibration);

        RefreshLabels();
    }

    // ── Slider Setup ────────────────────────────────────────────

    private void SetupSlider(Slider slider, float min, float max,
                             UnityEngine.Events.UnityAction<float> callback)
    {
        if (slider == null) return;
        slider.minValue = min;
        slider.maxValue = max;
        slider.onValueChanged.AddListener(callback);
    }

    // ── Callbacks ───────────────────────────────────────────────

    private void OnPositionChanged(float _)
    {
        if (_isUpdating || tracker == null) return;

        tracker.positionOffset = new Vector3(
            sliderPosX != null ? sliderPosX.value : 0f,
            sliderPosY != null ? sliderPosY.value : 0f,
            sliderPosZ != null ? sliderPosZ.value : 0f);

        RefreshLabels();
    }

    private void OnRotationChanged(float _)
    {
        if (_isUpdating || tracker == null) return;

        tracker.rotationOffset = new Vector3(
            sliderRotX != null ? sliderRotX.value : 0f,
            sliderRotY != null ? sliderRotY.value : 0f,
            sliderRotZ != null ? sliderRotZ.value : 0f);

        RefreshLabels();
    }

    // ── Label Refresh ───────────────────────────────────────────

    private void RefreshLabels()
    {
        SetLabel(labelPosX, sliderPosX, "{0:F3} m");
        SetLabel(labelPosY, sliderPosY, "{0:F3} m");
        SetLabel(labelPosZ, sliderPosZ, "{0:F3} m");

        SetLabel(labelRotX, sliderRotX, "{0:F1}°");
        SetLabel(labelRotY, sliderRotY, "{0:F1}°");
        SetLabel(labelRotZ, sliderRotZ, "{0:F1}°");
    }

    private static void SetLabel(TMP_Text label, Slider slider, string fmt)
    {
        if (label != null && slider != null)
            label.text = string.Format(fmt, slider.value);
    }

    // ── Reset ───────────────────────────────────────────────────

    /// <summary>Resets the tracker offsets to zero and updates sliders.</summary>
    public void ResetPosition()
    {
        _isUpdating = true;

        if (tracker != null)
        {
            tracker.ResetOffsets();
        }

        if (sliderPosX != null) sliderPosX.value = 0f;
        if (sliderPosY != null) sliderPosY.value = 0f;
        if (sliderPosZ != null) sliderPosZ.value = 0f;

        if (sliderRotX != null) sliderRotX.value = 0f;
        if (sliderRotY != null) sliderRotY.value = 0f;
        if (sliderRotZ != null) sliderRotZ.value = 0f;

        _isUpdating = false;
        RefreshLabels();
    }

    /// <summary>
    /// Wipes all spatial anchors and clears the saved calibration offsets from PlayerPrefs.
    /// </summary>
    public void ResetCalibration()
    {
        // 1. Wipe spatial anchors
        SpatialAnchorManager mgr = anchorManager != null
            ? anchorManager
            : SpatialAnchorManager.Instance;

        if (mgr != null)
        {
            mgr.ResetCalibration();
        }

        // 2. Clear saved offsets
        ClearSavedOffsets();

        // 3. Reset current position
        ResetPosition();

        Debug.Log("[Calibration] Calibration fully reset and wiped.");
    }

    // ── Save Calibration ────────────────────────────────────────

    /// <summary>
    /// Saves the current spatial anchors (via SpatialAnchorManager)
    /// and persists the calibration offsets to PlayerPrefs so the
    /// robot base reappears at the same place on the next launch.
    /// </summary>
    public void SaveCalibration()
    {
        // Offsets are synchronous and independent of platform anchor persistence.
        SaveCalibrationOffsets();

        // Per-limb JSON (arm.json / leg.json, adb-pullable). RobotBase offsets and anchors above are
        // room-specific and deliberately not part of it.
        LimbCalibrationStore.SaveAll("CalibrationUIManager.SaveCalibration");
        var leg = FindFirstObjectByType<LegRigPlacement>();
        if (leg != null && leg.HasPlacement) leg.SavePrefs();

        // 1. Tell SpatialAnchorManager to save any un-anchored markers
        SpatialAnchorManager mgr = anchorManager != null
            ? anchorManager
            : SpatialAnchorManager.Instance;

        if (mgr != null)
        {
            mgr.SaveAllAnchors(result =>
            {
                if (result.Success)
                {
                    Debug.Log($"[Calibration] Calibration saved successfully " +
                        $"({result.Succeeded}/{result.Requested} anchors persisted).");
                }
                else
                {
                    Debug.LogError($"[Calibration] Offsets were saved, but spatial anchors were not fully persisted " +
                        $"({result.Succeeded}/{result.Requested}). {result.FailureDetail}");
                }
            });
            Debug.Log("[Calibration] Spatial anchors save requested.");
        }
        else
        {
            Debug.LogWarning("[Calibration] Offsets saved, but no SpatialAnchorManager was found.");
        }
    }

    // ── Offset Persistence ──────────────────────────────────────

    private void SaveCalibrationOffsets()
    {
        if (tracker == null) return;

        PlayerPrefs.SetFloat(PrefsPosX, tracker.positionOffset.x);
        PlayerPrefs.SetFloat(PrefsPosY, tracker.positionOffset.y);
        PlayerPrefs.SetFloat(PrefsPosZ, tracker.positionOffset.z);
        PlayerPrefs.SetFloat(PrefsRotX, tracker.rotationOffset.x);
        PlayerPrefs.SetFloat(PrefsRotY, tracker.rotationOffset.y);
        PlayerPrefs.SetFloat(PrefsRotZ, tracker.rotationOffset.z);
        PlayerPrefs.SetInt(PrefsSaved, 1);
        PlayerPrefs.Save();
    }

    private void LoadCalibrationOffsets()
    {
        if (tracker == null) return;
        if (PlayerPrefs.GetInt(PrefsSaved, 0) != 1) return;

        Vector3 pos = new Vector3(
            PlayerPrefs.GetFloat(PrefsPosX, 0f),
            PlayerPrefs.GetFloat(PrefsPosY, 0f),
            PlayerPrefs.GetFloat(PrefsPosZ, 0f));

        Vector3 rot = new Vector3(
            PlayerPrefs.GetFloat(PrefsRotX, 0f),
            PlayerPrefs.GetFloat(PrefsRotY, 0f),
            PlayerPrefs.GetFloat(PrefsRotZ, 0f));

        tracker.positionOffset = pos;
        tracker.rotationOffset = rot;

        Debug.Log($"[Calibration] Loaded saved offsets — pos={pos}, rot={rot}");
    }

    private void ClearSavedOffsets()
    {
        PlayerPrefs.DeleteKey(PrefsPosX);
        PlayerPrefs.DeleteKey(PrefsPosY);
        PlayerPrefs.DeleteKey(PrefsPosZ);
        PlayerPrefs.DeleteKey(PrefsRotX);
        PlayerPrefs.DeleteKey(PrefsRotY);
        PlayerPrefs.DeleteKey(PrefsRotZ);
        PlayerPrefs.DeleteKey(PrefsSaved);
        PlayerPrefs.Save();
    }
}
