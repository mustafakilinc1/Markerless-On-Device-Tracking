using UnityEngine;
using UnityEngine.Events;
using UnityEngine.XR.Interaction.Toolkit;
using UnityEngine.XR.Interaction.Toolkit.Attachment;
using UnityEngine.XR.Interaction.Toolkit.Interactables;
using UnityEngine.XR.Interaction.Toolkit.Interactors;

/// <summary>
/// A 3D slider whose handle slides along one local axis. Works with any XRI interactor:
/// controller or hand, near grab (pinch/grip the handle) or far (point the ray at the
/// handle and pinch/trigger, then sweep the ray).
///
/// The grab interactable is used only for hover/select. It never moves the handle itself
/// (trackPosition/trackRotation are forced off): XRGrabInteractable also writes the pose in
/// OnBeforeRender, after LateUpdate, so letting it move the handle and then clamping it
/// back made the handle render off the track. Instead the slider reads the interactor's
/// attach point and projects its motion onto the track, relative to where the grab started,
/// so grabbing never makes the value jump.
/// </summary>
public class XR3DSlider : MonoBehaviour
{
    [Header("Elements")]
    public Transform track;
    public Transform handle;
    public XRGrabInteractable grabInteractable;
    public UnityEngine.UI.Slider linkedUISlider;

    [Header("Constraints")]
    [Tooltip("Slide axis, in the handle's parent space.")]
    public Vector3 localAxis = Vector3.right;
    [Tooltip("Track length, in the handle's parent space units.")]
    public float trackLength = 0.5f;

    [Header("Far interaction")]
    [Tooltip("Multiplier on the far-ray hit point's motion along the track. 1 = the handle " +
             "follows the ray's hit point exactly.")]
    [Min(0.1f)] public float farGain = 1f;

    [Tooltip("0 = handle tracks the hand/ray exactly; higher = steadier but laggier. " +
             "Hides hand-tracking pinch jitter.")]
    [Range(0f, 1f)] public float smoothing = 0.35f;

    [Header("Events")]
    public UnityEvent<float> onValueChanged = new UnityEvent<float>();

    [Header("Current Value")]
    [Range(0f, 1f)]
    public float value;

    public float Value
    {
        get => value;
        set
        {
            this.value = Mathf.Clamp01(value);
            UpdateHandlePosition();
            if (linkedUISlider != null) linkedUISlider.value = this.value;
            onValueChanged?.Invoke(this.value);
        }
    }

    IXRSelectInteractor _interactor;
    Vector3 _grabStartWorld;
    float _grabStartValue;
    float _targetValue;
    bool _isFar;

    void Awake()
    {
        if (grabInteractable == null && handle != null)
            grabInteractable = handle.GetComponent<XRGrabInteractable>();
    }

    void OnEnable()
    {
        if (grabInteractable == null) return;
        // The slider owns the handle pose; the interactable only reports hover/select.
        grabInteractable.trackPosition = false;
        grabInteractable.trackRotation = false;
        grabInteractable.trackScale = false;
        grabInteractable.throwOnDetach = false;
        // Do not pull the handle to the hand when grabbed from far.
        grabInteractable.farAttachMode = InteractableFarAttachMode.Far;
        grabInteractable.selectEntered.AddListener(OnSelectEntered);
        grabInteractable.selectExited.AddListener(OnSelectExited);
    }

    void OnDisable()
    {
        if (grabInteractable == null) return;
        grabInteractable.selectEntered.RemoveListener(OnSelectEntered);
        grabInteractable.selectExited.RemoveListener(OnSelectExited);
        _interactor = null;
    }

    void Start()
    {
        if (linkedUISlider != null)
        {
            value = linkedUISlider.value;
            linkedUISlider.onValueChanged.AddListener(v =>
            {
                if (_interactor != null) return; // being dragged here: we are the source
                value = Mathf.Clamp01(v);
                UpdateHandlePosition();
            });
        }
        UpdateHandlePosition();
    }

    void OnSelectEntered(SelectEnterEventArgs args)
    {
        _interactor = args.interactorObject;
        _grabStartWorld = InteractorPoint();
        _grabStartValue = value;
        _targetValue = value;
        _isFar = args.interactorObject is XRRayInteractor ||
                 (args.interactorObject is NearFarInteractor nf &&
                  nf.selectionRegion.Value == NearFarInteractor.Region.Far);
    }

    void OnSelectExited(SelectExitEventArgs args)
    {
        if (args.interactorObject != _interactor) return;
        _interactor = null;
        if (!Mathf.Approximately(value, _targetValue)) SetValueInternal(_targetValue);
    }

    Vector3 InteractorPoint()
    {
        var attach = _interactor.GetAttachTransform(grabInteractable);
        return attach != null ? attach.position : _interactor.transform.position;
    }

    void LateUpdate()
    {
        if (_interactor == null || handle == null || trackLength <= 0f) return;

        // Track vector in world space (includes parent scale, e.g. the canvas-hosted slider).
        Transform space = handle.parent != null ? handle.parent : transform;
        Vector3 worldTrack = space.TransformVector(localAxis.normalized * trackLength);
        float worldLength = worldTrack.magnitude;
        if (worldLength < 1e-5f) return;
        Vector3 worldAxis = worldTrack / worldLength;

        float along = Vector3.Dot(InteractorPoint() - _grabStartWorld, worldAxis);
        if (_isFar) along *= farGain;
        _targetValue = Mathf.Clamp01(_grabStartValue + along / worldLength);

        // Exponential smoothing toward the target: steadies pinch-ray jitter without lag
        // on deliberate sweeps (alpha 1 = no smoothing).
        float alpha = 1f - smoothing * 0.9f;
        float newValue = Mathf.Abs(_targetValue - value) < 1e-4f
            ? _targetValue
            : Mathf.Lerp(value, _targetValue, alpha);

        if (!Mathf.Approximately(value, newValue))
            SetValueInternal(newValue); // no per-frame logging: Debug.Log hitches on Quest
    }

    void SetValueInternal(float v)
    {
        value = Mathf.Clamp01(v);
        UpdateHandlePosition();
        if (linkedUISlider != null) linkedUISlider.value = value; // its listener ignores us while dragging
        onValueChanged?.Invoke(value);
    }

    void UpdateHandlePosition()
    {
        if (handle == null) return;
        float halfLength = trackLength / 2f;
        float projection = (value * trackLength) - halfLength;
        handle.localPosition = localAxis.normalized * projection;
    }
}
