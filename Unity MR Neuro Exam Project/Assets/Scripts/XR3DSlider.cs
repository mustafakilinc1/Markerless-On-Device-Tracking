using UnityEngine;
using UnityEngine.Events;
using UnityEngine.XR.Interaction.Toolkit.Interactables;

public class XR3DSlider : MonoBehaviour
{
    [Header("Elements")]
    public Transform track;
    public Transform handle;
    public XRGrabInteractable grabInteractable;
    public UnityEngine.UI.Slider linkedUISlider;

    [Header("Constraints")]
    public Vector3 localAxis = Vector3.right;
    public float trackLength = 0.5f;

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

    private void Start()
    {
        Debug.Log($"[XR3DSlider] Started on {name}. Grab: {grabInteractable}, Handle: {handle}", this);
        if (grabInteractable == null && handle != null)
        {
            grabInteractable = handle.GetComponent<XRGrabInteractable>();
        }

        if (linkedUISlider != null) {
            this.value = linkedUISlider.value;
            linkedUISlider.onValueChanged.AddListener((v) => {
                if (!grabInteractable.isSelected) {
                    this.value = v;
                    UpdateHandlePosition();
                }
            });
        }
        UpdateHandlePosition();
    }

    private void LateUpdate()
    {
        if (grabInteractable != null && grabInteractable.isSelected)
        {
            UpdateFromHandle();
        }
    }

    private void UpdateFromHandle()
    {
        if (handle == null) return;
        Vector3 localPos = handle.localPosition;
        float projection = Vector3.Dot(localPos, localAxis.normalized);
        float halfLength = trackLength / 2f;
        projection = Mathf.Clamp(projection, -halfLength, halfLength);
        float newValue = (projection + halfLength) / trackLength;
        handle.localPosition = localAxis.normalized * projection;
        if (!Mathf.Approximately(value, newValue))
        {
            value = newValue;
            Debug.Log($"[XR3DSlider] Value changed: {value}", this);
            if (linkedUISlider != null) linkedUISlider.value = value;
            onValueChanged?.Invoke(value);
        }
    }

    private void UpdateHandlePosition()
    {
        if (handle == null) return;
        float halfLength = trackLength / 2f;
        float projection = (value * trackLength) - halfLength;
        handle.localPosition = localAxis.normalized * projection;
    }
}
