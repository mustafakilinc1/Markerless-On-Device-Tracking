using UnityEngine;
using UnityEngine.UI;
using TMPro;

/// <summary>
/// Manages a single set of 6-DoF position/rotation sliders for 3DGS splat model offset calibration.
/// Dynamically binds to any component implementing ISplatOffsetController.
/// </summary>
public class SplatOffsetCalibrationUIManager : MonoBehaviour
{
    [Header("Target")]
    [Tooltip("The component (implementing ISplatOffsetController) whose offsets will be adjusted.")]
    public MonoBehaviour targetController;

    [Header("Adjustment Ranges")]
    [Tooltip("How far the model can be moved in meters (+/-).")]
    public float posRange = 0.2f;
    [Tooltip("How far the model can be rotated in degrees (+/-).")]
    public float rotRange = 45f;
    [Tooltip("How far the model's scale offset can move (+/-). 0.5 allows 50%-150% size.")]
    public float scaleRange = 0.5f;

    // UI Cache
    private Slider _sliderPosX;
    private Slider _sliderPosY;
    private Slider _sliderPosZ;
    private Slider _sliderRotX;
    private Slider _sliderRotY;
    private Slider _sliderRotZ;
    private Slider _sliderScale;

    private TMP_Text _labelPosX;
    private TMP_Text _labelPosY;
    private TMP_Text _labelPosZ;
    private TMP_Text _labelRotX;
    private TMP_Text _labelRotY;
    private TMP_Text _labelRotZ;
    private TMP_Text _labelScale;

    private GameObject _scaleRow;

    private Slider _sliderSimAngle;
    private TMP_Text _labelSimAngle;
    private GameObject _simAngleRow;

    private Button _saveButton;
    private Button _resetButton;

    private ISplatOffsetController _controller;
    private IScalableSplatOffsetController _scalableController;
    // Set only when the target is the forearm controller — that panel gets a live
    // hinge slider so the arm can be swept while dialling in the rotation offset.
    private TelemetrySplatAvatarController _telemetryController;
    private bool _isUpdating;

    // A coroutine Start that yields one frame: the controllers load their saved PlayerPrefs
    // offsets in their own Start(), and Start order across objects is undefined. Reading
    // them first showed every slider at 0 after a restart, and since OnSliderChanged writes
    // ALL sliders back, the first nudge silently wiped the saved scale/offsets (and Save
    // then persisted the zeros).
    System.Collections.IEnumerator Start()
    {
        AdaptiveUi.FitButtonLabels(transform);
        AdaptiveUi.FitSliderRows(transform);

        yield return null;

        if (targetController == null)
        {
            // These panels are named Arm and Forearm in the runtime scene. Resolve
            // the matching controller so a lost serialized reference does not leave
            // the calibration panel non-functional in a player build.
            targetController = name.IndexOf("Forearm", System.StringComparison.OrdinalIgnoreCase) >= 0
                ? TelemetrySplatAvatarController.Active
                : FindFirstObjectByType<SplatArmOffsetController>();

            if (targetController == null)
            {
                Debug.LogError($"[SplatOffsetCalib] No compatible target controller found for {name}!");
                yield break;
            }

            Debug.Log($"[SplatOffsetCalib] Auto-connected {name} to {targetController.name}.");
        }

        _controller = targetController as ISplatOffsetController;
        if (_controller == null)
        {
            Debug.LogError($"[SplatOffsetCalib] Target controller on {name} does not implement ISplatOffsetController!");
            yield break;
        }
        _scalableController = targetController as IScalableSplatOffsetController;
        _telemetryController = targetController as TelemetrySplatAvatarController;

        // Cache UI elements from children automatically
        CacheUIElements();

        // Only show the scale row when the target actually supports scaling
        // (e.g. the forearm's size must stay fixed, so its panel has no scale row wired here).
        if (_scaleRow != null)
        {
            _scaleRow.SetActive(_scalableController != null);
        }

        // The simulated-angle row only means anything for the hinge controller.
        if (_simAngleRow != null)
        {
            _simAngleRow.SetActive(_telemetryController != null);
        }

        // Bind sliders and buttons
        _isUpdating = true;

        SetupSlider(_sliderPosX, -posRange, posRange, _controller.PositionOffset.x, OnSliderChanged);
        SetupSlider(_sliderPosY, -posRange, posRange, _controller.PositionOffset.y, OnSliderChanged);
        SetupSlider(_sliderPosZ, -posRange, posRange, _controller.PositionOffset.z, OnSliderChanged);

        SetupSlider(_sliderRotX, -rotRange, rotRange, _controller.RotationOffset.x, OnSliderChanged);
        SetupSlider(_sliderRotY, -rotRange, rotRange, _controller.RotationOffset.y, OnSliderChanged);
        SetupSlider(_sliderRotZ, -rotRange, rotRange, _controller.RotationOffset.z, OnSliderChanged);

        if (_scalableController != null)
        {
            SetupSlider(_sliderScale, -scaleRange, scaleRange, _scalableController.ScaleOffset, OnSliderChanged);
        }

        // Live hinge sweep: lets the operator drive the virtual arm across its whole
        // range while adjusting RX/RY/RZ, instead of having to move the physical arm.
        if (_telemetryController != null)
        {
            SetupSlider(_sliderSimAngle,
                _telemetryController.minAngleLimit,
                _telemetryController.maxAngleLimit,
                Mathf.Clamp(_telemetryController.simulatedAngle,
                    _telemetryController.minAngleLimit, _telemetryController.maxAngleLimit),
                OnSimAngleChanged);
        }

        _isUpdating = false;

        if (_saveButton != null) _saveButton.onClick.AddListener(SaveCalibration);
        if (_resetButton != null) _resetButton.onClick.AddListener(ResetCalibration);

        RefreshLabels();
    }

    private void CacheUIElements()
    {
        _sliderPosX = transform.Find("X Row/Slider")?.GetComponent<Slider>();
        _sliderPosY = transform.Find("Y Row/Slider")?.GetComponent<Slider>();
        _sliderPosZ = transform.Find("Z Row/Slider")?.GetComponent<Slider>();
        _sliderRotX = transform.Find("RX Row/Slider")?.GetComponent<Slider>();
        _sliderRotY = transform.Find("RY Row/Slider")?.GetComponent<Slider>();
        _sliderRotZ = transform.Find("RZ Row/Slider")?.GetComponent<Slider>();

        _labelPosX = transform.Find("X Row/Value")?.GetComponent<TMP_Text>();
        _labelPosY = transform.Find("Y Row/Value")?.GetComponent<TMP_Text>();
        _labelPosZ = transform.Find("Z Row/Value")?.GetComponent<TMP_Text>();
        _labelRotX = transform.Find("RX Row/Value")?.GetComponent<TMP_Text>();
        _labelRotY = transform.Find("RY Row/Value")?.GetComponent<TMP_Text>();
        _labelRotZ = transform.Find("RZ Row/Value")?.GetComponent<TMP_Text>();

        _scaleRow = transform.Find("Scale Row")?.gameObject;
        _sliderScale = transform.Find("Scale Row/Slider")?.GetComponent<Slider>();
        _labelScale = transform.Find("Scale Row/Value")?.GetComponent<TMP_Text>();

        _simAngleRow = transform.Find("SimulatedAngle")?.gameObject;
        _sliderSimAngle = transform.Find("SimulatedAngle/Slider")?.GetComponent<Slider>();
        _labelSimAngle = transform.Find("SimulatedAngle/Value")?.GetComponent<TMP_Text>();

        _saveButton = transform.Find("Save Button")?.GetComponent<Button>();
        _resetButton = transform.Find("Reset Button")?.GetComponent<Button>();
    }

    private void SetupSlider(Slider slider, float min, float max, float value, UnityEngine.Events.UnityAction<float> callback)
    {
        if (slider == null) return;
        slider.minValue = min;
        slider.maxValue = max;
        slider.value = value;
        slider.onValueChanged.AddListener(callback);
    }

    private void OnSliderChanged(float _)
    {
        if (_isUpdating || _controller == null) return;

        _controller.PositionOffset = new Vector3(
            _sliderPosX != null ? _sliderPosX.value : 0f,
            _sliderPosY != null ? _sliderPosY.value : 0f,
            _sliderPosZ != null ? _sliderPosZ.value : 0f
        );

        _controller.RotationOffset = new Vector3(
            _sliderRotX != null ? _sliderRotX.value : 0f,
            _sliderRotY != null ? _sliderRotY.value : 0f,
            _sliderRotZ != null ? _sliderRotZ.value : 0f
        );

        if (_scalableController != null && _sliderScale != null)
        {
            _scalableController.ScaleOffset = _sliderScale.value;
        }

        RefreshLabels();
    }

    /// <summary>
    /// Drives the hinge directly from the panel. Kept separate from
    /// <see cref="OnSliderChanged"/> so a hinge sweep never rewrites the offsets.
    /// </summary>
    private void OnSimAngleChanged(float value)
    {
        if (_isUpdating || _telemetryController == null) return;

        _telemetryController.simulatedAngle = value;
        RefreshLabels();
    }

    private void RefreshLabels()
    {
        if (_controller == null) return;
        SetLabel(_labelPosX, _controller.PositionOffset.x, "{0:F3} m");
        SetLabel(_labelPosY, _controller.PositionOffset.y, "{0:F3} m");
        SetLabel(_labelPosZ, _controller.PositionOffset.z, "{0:F3} m");

        SetLabel(_labelRotX, _controller.RotationOffset.x, "{0:F1}°");
        SetLabel(_labelRotY, _controller.RotationOffset.y, "{0:F1}°");
        SetLabel(_labelRotZ, _controller.RotationOffset.z, "{0:F1}°");

        if (_scalableController != null)
        {
            SetLabel(_labelScale, (1f + _scalableController.ScaleOffset) * 100f, "{0:F0}%");
        }

        if (_telemetryController != null)
        {
            SetLabel(_labelSimAngle, _telemetryController.simulatedAngle, "{0:F1}°");
        }
    }

    private void SetLabel(TMP_Text label, float value, string format)
    {
        if (label != null)
            label.text = string.Format(format, value);
    }

    /// <summary>
    /// Moves the sliders to the controller's current offsets without writing them back,
    /// for code that changes the offsets directly (ArmLandmarkAligner).
    /// </summary>
    public void SyncSlidersFromController()
    {
        if (_controller == null) return;
        _isUpdating = true;
        if (_sliderPosX) _sliderPosX.value = _controller.PositionOffset.x;
        if (_sliderPosY) _sliderPosY.value = _controller.PositionOffset.y;
        if (_sliderPosZ) _sliderPosZ.value = _controller.PositionOffset.z;
        if (_sliderRotX) _sliderRotX.value = _controller.RotationOffset.x;
        if (_sliderRotY) _sliderRotY.value = _controller.RotationOffset.y;
        if (_sliderRotZ) _sliderRotZ.value = _controller.RotationOffset.z;
        if (_scalableController != null && _sliderScale) _sliderScale.value = _scalableController.ScaleOffset;
        _isUpdating = false;
        RefreshLabels();
    }

    public void SaveCalibration()
    {
        if (_controller != null)
        {
            _controller.SaveCalibration();
        }
    }

    public void ResetCalibration()
    {
        if (_controller == null) return;

        _isUpdating = true;

        _controller.ResetOffsets();

        if (_sliderPosX) _sliderPosX.value = 0f;
        if (_sliderPosY) _sliderPosY.value = 0f;
        if (_sliderPosZ) _sliderPosZ.value = 0f;

        if (_sliderRotX) _sliderRotX.value = 0f;
        if (_sliderRotY) _sliderRotY.value = 0f;
        if (_sliderRotZ) _sliderRotZ.value = 0f;

        if (_sliderScale) _sliderScale.value = 0f;

        _isUpdating = false;

        RefreshLabels();
    }
}
