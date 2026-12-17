using UnityEngine;
using TMPro;

/// <summary>
/// Attached to the "Header (1)" TextMeshProUGUI element in the TrackingOffsetCanvas.
/// Displays the live elbow joint angle from TelemetrySplatAvatarController in real-time.
/// </summary>
public class ElbowAngleDisplay : MonoBehaviour
{
    private TMP_Text _textLabel;
    private TelemetrySplatAvatarController _controller;

    void Start()
    {
        _textLabel = GetComponent<TMP_Text>();
        _controller = TelemetrySplatAvatarController.Active;
        if (_controller == null)
        {
            Debug.LogWarning("[ElbowAngleDisplay] TelemetrySplatAvatarController not found in scene.");
        }
    }

    void OnEnable() { LimbRigManager.LimbChanged += OnLimbChanged; }
    void OnDisable() { LimbRigManager.LimbChanged -= OnLimbChanged; }
    void OnLimbChanged(Limb limb) { _controller = TelemetrySplatAvatarController.Active; }

    void Update()
    {
        if (_textLabel != null && _controller != null)
        {
            _textLabel.text = $"Angle Value: {_controller.CurrentAngle:F1}°";
        }
    }
}
