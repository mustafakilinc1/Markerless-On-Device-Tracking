// ──────────────────────────────────────────────────────────────
// ArmCalibrationUIManager.cs
// Runtime sliders to adjust the local position & rotation of the
// robot arm relative to its parent (RobotBase).
//
// SETUP:
//   1. Attach this to your 'ArmCanvas'.
//   2. Assign the 'arm' Transform (child of RobotBase) to targetArm.
//   3. Link the 6 sliders and 6 TMP labels for XYZ Pos/Rot.
//   4. (Optional) Link 'Save' and 'Reset' buttons.
// ──────────────────────────────────────────────────────────────

using UnityEngine;
using UnityEngine.UI;
using TMPro;

/// <summary>
/// Provides a UI interface to fine-tune the robot arm's position
/// and rotation relative to the base. Saves offsets to PlayerPrefs.
/// </summary>
public class ArmCalibrationUIManager : MonoBehaviour
{
    [Header("Target")]
    [Tooltip("The Transform to be calibrated (the 'arm' root).")]
    public Transform targetArm;

    [Header("Position Sliders")]
    public Slider sliderPosX;
    public Slider sliderPosY;
    public Slider sliderPosZ;

    [Header("Position Value Labels")]
    public TMP_Text labelPosX;
    public TMP_Text labelPosY;
    public TMP_Text labelPosZ;

    [Header("Rotation Sliders")]
    public Slider sliderRotX;
    public Slider sliderRotY;
    public Slider sliderRotZ;

    [Header("Rotation Value Labels")]
    public TMP_Text labelRotX;
    public TMP_Text labelRotY;
    public TMP_Text labelRotZ;

    [Header("Controls")]
    public Button saveButton;
    public Button resetButton;

    [Header("Adjustment Ranges")]
    [Tooltip("How far the arm can be moved in meters (+/-).")]
    public float posRange = 0.2f;
    [Tooltip("How far the arm can be rotated in degrees (+/-).")]
    public float rotRange = 45f;

    // ── Internal State ──────────────────────────────────────────

    private Vector3 _initialLocalPos;
    private Vector3 _initialLocalRot;
    
    private Vector3 _currentPosOffset;
    private Vector3 _currentRotOffset;

    private bool _isUpdating;

    [Tooltip("Namespaces the saved PlayerPrefs offsets, which only fit the arm geometry they " +
             "were saved against. Change it when the arm geometry changes. Empty = original keys.")]
    [SerializeField] private string calibrationProfile = "";

    // Per-limb: a target that belongs to the leg rig gets its own keys (arm keys are unchanged).
    private string EffectiveProfile
    {
        get
        {
            if (!string.IsNullOrEmpty(calibrationProfile)) return calibrationProfile;
            var rig = targetArm != null ? targetArm.GetComponentInParent<LimbRig>() : null;
            return rig != null && rig.limb == Limb.Leg ? (string.IsNullOrEmpty(rig.calibrationProfile) ? "leg" : rig.calibrationProfile) : "";
        }
    }
    private string PrefKeyPos => string.IsNullOrEmpty(EffectiveProfile)
        ? "ArmCalib_Pos" : $"ArmCalib_{EffectiveProfile}_Pos";
    private string PrefKeyRot => string.IsNullOrEmpty(EffectiveProfile)
        ? "ArmCalib_Rot" : $"ArmCalib_{EffectiveProfile}_Rot";

    // ── Lifecycle ───────────────────────────────────────────────

    void Start()
    {
        AdaptiveUi.FitButtonLabels(transform);
        AdaptiveUi.FitSliderRows(transform);

        if (targetArm == null)
        {
            Debug.LogError("[ArmCalibration] No target arm assigned!");
            return;
        }

        // 1. Capture the 'clean' prefab state as the base reference
        _initialLocalPos = targetArm.localPosition;
        _initialLocalRot = targetArm.localEulerAngles;

        // 2. Load any previous calibration
        LoadCalibration();

        // 3. Initialize sliders
        _isUpdating = true;
        
        SetupSlider(sliderPosX, -posRange, posRange, _currentPosOffset.x, OnSliderChanged);
        SetupSlider(sliderPosY, -posRange, posRange, _currentPosOffset.y, OnSliderChanged);
        SetupSlider(sliderPosZ, -posRange, posRange, _currentPosOffset.z, OnSliderChanged);

        SetupSlider(sliderRotX, -rotRange, rotRange, _currentRotOffset.x, OnSliderChanged);
        SetupSlider(sliderRotY, -rotRange, rotRange, _currentRotOffset.y, OnSliderChanged);
        SetupSlider(sliderRotZ, -rotRange, rotRange, _currentRotOffset.z, OnSliderChanged);
        
        _isUpdating = false;

        // 4. Hook up buttons
        if (saveButton != null) saveButton.onClick.AddListener(SaveCalibration);
        if (resetButton != null) resetButton.onClick.AddListener(ResetCalibration);

        // 5. Initial visual refresh
        ApplyCalibration();
        RefreshLabels();
    }

    private void SetupSlider(Slider slider, float min, float max, float value, UnityEngine.Events.UnityAction<float> callback)
    {
        if (slider == null) return;
        slider.minValue = min;
        slider.maxValue = max;
        slider.value = value;
        slider.onValueChanged.AddListener(callback);
    }

    // ── Callbacks ───────────────────────────────────────────────

    private void OnSliderChanged(float _)
    {
        if (_isUpdating) return;

        _currentPosOffset = new Vector3(
            sliderPosX != null ? sliderPosX.value : 0f,
            sliderPosY != null ? sliderPosY.value : 0f,
            sliderPosZ != null ? sliderPosZ.value : 0f
        );

        _currentRotOffset = new Vector3(
            sliderRotX != null ? sliderRotX.value : 0f,
            sliderRotY != null ? sliderRotY.value : 0f,
            sliderRotZ != null ? sliderRotZ.value : 0f
        );

        ApplyCalibration();
        RefreshLabels();
    }

    private void ApplyCalibration()
    {
        if (targetArm == null) return;
        
        targetArm.localPosition = _initialLocalPos + _currentPosOffset;
        targetArm.localRotation = Quaternion.Euler(_initialLocalRot + _currentRotOffset);
    }

    private void RefreshLabels()
    {
        SetLabel(labelPosX, _currentPosOffset.x, "{0:F3} m");
        SetLabel(labelPosY, _currentPosOffset.y, "{0:F3} m");
        SetLabel(labelPosZ, _currentPosOffset.z, "{0:F3} m");

        SetLabel(labelRotX, _currentRotOffset.x, "{0:F1}°");
        SetLabel(labelRotY, _currentRotOffset.y, "{0:F1}°");
        SetLabel(labelRotZ, _currentRotOffset.z, "{0:F1}°");
    }

    private void SetLabel(TMP_Text label, float value, string format)
    {
        if (label != null)
            label.text = string.Format(format, value);
    }

    // ── Persistence ─────────────────────────────────────────────

    public void SaveCalibration()
    {
        PlayerPrefs.SetFloat(PrefKeyPos + "X", _currentPosOffset.x);
        PlayerPrefs.SetFloat(PrefKeyPos + "Y", _currentPosOffset.y);
        PlayerPrefs.SetFloat(PrefKeyPos + "Z", _currentPosOffset.z);
        
        PlayerPrefs.SetFloat(PrefKeyRot + "X", _currentRotOffset.x);
        PlayerPrefs.SetFloat(PrefKeyRot + "Y", _currentRotOffset.y);
        PlayerPrefs.SetFloat(PrefKeyRot + "Z", _currentRotOffset.z);
        
        PlayerPrefs.Save();
        Debug.Log("[ArmCalibration] Settings saved to PlayerPrefs.");
    }

    private void LoadCalibration()
    {
        _currentPosOffset.x = PlayerPrefs.GetFloat(PrefKeyPos + "X", 0f);
        _currentPosOffset.y = PlayerPrefs.GetFloat(PrefKeyPos + "Y", 0f);
        _currentPosOffset.z = PlayerPrefs.GetFloat(PrefKeyPos + "Z", 0f);

        _currentRotOffset.x = PlayerPrefs.GetFloat(PrefKeyRot + "X", 0f);
        _currentRotOffset.y = PlayerPrefs.GetFloat(PrefKeyRot + "Y", 0f);
        _currentRotOffset.z = PlayerPrefs.GetFloat(PrefKeyRot + "Z", 0f);
    }

    public void ResetCalibration()
    {
        _isUpdating = true;
        
        if (sliderPosX) sliderPosX.value = 0f;
        if (sliderPosY) sliderPosY.value = 0f;
        if (sliderPosZ) sliderPosZ.value = 0f;
        
        if (sliderRotX) sliderRotX.value = 0f;
        if (sliderRotY) sliderRotY.value = 0f;
        if (sliderRotZ) sliderRotZ.value = 0f;

        _currentPosOffset = Vector3.zero;
        _currentRotOffset = Vector3.zero;
        
        _isUpdating = false;

        ApplyCalibration();
        RefreshLabels();
    }
}
