// ──────────────────────────────────────────────────────────────
// ArmArticulator.cs
// Applies the parsed flexAngle to the elbow joint GameObject.
//
// Migrated from ArmView.swift .onReceive(bluetoothManager
// .$latestSensorData) block.
// ──────────────────────────────────────────────────────────────

using UnityEngine;

/// <summary>
/// Attach to the <b>elbow joint</b> GameObject (the "arm" entity
/// from the AVP project).  Subscribes to
/// <see cref="HM10BluetoothManager.OnSensorDataReceived"/> and
/// rotates the joint in real-time.
///
/// <para>The AVP code uses <c>simd_quatf(angle:, axis: (0,0,1))</c>,
/// i.e. Z-axis rotation.  Unity's left-handed coordinate system may
/// require a different axis depending on your model's rigging —
/// select the correct one via <see cref="flexAxis"/>.</para>
/// </summary>
public class ArmArticulator : MonoBehaviour
{
    /// <summary>Which local axis represents forearm flexion.</summary>
    public enum RotationAxis
    {
        PositiveX,
        NegativeX,
        PositiveY,
        NegativeY,
        PositiveZ,
        NegativeZ
    }

    // ── Configuration ───────────────────────────────────────────

    [Header("Rotation")]
    [Tooltip(
        "Local axis for elbow flexion.\n" +
        "For your specific model (forearm/hand), X-axis is the pivot.")]
    public RotationAxis flexAxis = RotationAxis.PositiveX;

    [Header("Smoothing")]
    [Tooltip("Exponential smoothing speed. 0 = instant (no smoothing).")]
    [Range(0f, 50f)]
    public float smoothingSpeed = 0f;

    // ── Debug / Inspector ───────────────────────────────────────

    [Header("Debug (read-only)")]
    [SerializeField] private float _currentAngle;
    [SerializeField] private float _targetAngle;

    private bool _hasTarget;

    // ── Lifecycle ───────────────────────────────────────────────

    private bool _isSubscribed;

    void OnEnable()
    {
        TrySubscribe();
    }

    void Start()
    {
        // Second chance to subscribe if manager wasn't ready in OnEnable
        TrySubscribe();
    }

    void OnDisable()
    {
        Unsubscribe();
    }

    private void TrySubscribe()
    {
        if (_isSubscribed) return;

        if (HM10BluetoothManager.Instance != null)
        {
            HM10BluetoothManager.Instance.OnSensorDataReceived += HandleSensorData;
            _isSubscribed = true;
        }
    }

    private void Unsubscribe()
    {
        if (!_isSubscribed) return;

        if (HM10BluetoothManager.Instance != null)
        {
            HM10BluetoothManager.Instance.OnSensorDataReceived -= HandleSensorData;
        }
        _isSubscribed = false;
    }

    void Update()
    {
        if (!_hasTarget) return;

        // ── Smooth or snap ──────────────────────────────────────
        if (smoothingSpeed > 0f)
        {
            float t = 1f - Mathf.Exp(-smoothingSpeed * Time.deltaTime);
            _currentAngle = Mathf.Lerp(_currentAngle, _targetAngle, t);
        }
        else
        {
            _currentAngle = _targetAngle;
        }

        transform.localRotation = BuildQuaternion(_currentAngle);
    }

    // ── Public API ──────────────────────────────────────────────

    /// <summary>
    /// Manually set the flex angle (e.g., from a debug slider or the
    /// <c>SemiCircleSlider</c> equivalent).  Useful when BLE is not
    /// connected.
    /// </summary>
    public void SetFlexAngle(float angleDegrees)
    {
        _targetAngle = angleDegrees;
        _hasTarget   = true;
    }

    // ── Internals ───────────────────────────────────────────────

    private void HandleSensorData(ArmSensorData data)
    {
        SetFlexAngle(data.flexAngle);
    }

    private Quaternion BuildQuaternion(float deg)
    {
        return flexAxis switch
        {
            RotationAxis.PositiveX => Quaternion.Euler(deg,  0f, 0f),
            RotationAxis.NegativeX => Quaternion.Euler(-deg, 0f, 0f),
            RotationAxis.PositiveY => Quaternion.Euler(0f,  deg, 0f),
            RotationAxis.NegativeY => Quaternion.Euler(0f, -deg, 0f),
            RotationAxis.PositiveZ => Quaternion.Euler(0f, 0f,  deg),
            RotationAxis.NegativeZ => Quaternion.Euler(0f, 0f, -deg),
            _ => Quaternion.identity,
        };
    }
}
