using UnityEngine;
using UnityEngine.UI;
using UnityEngine.XR.Interaction.Toolkit;
using UnityEngine.XR.Interaction.Toolkit.Interactables;
using UnityEngine.XR.Interaction.Toolkit.Interactors;

/// <summary>
/// A proxy that makes a 3D collider act as an interaction volume for a 2D UI Slider.
/// Allows XR Direct or Ray interactors to select and drag a 3D object to drive UI.
/// </summary>
[RequireComponent(typeof(XRSimpleInteractable))]
public class Slider3DProxy : MonoBehaviour
{
    [Tooltip("The UI Slider to drive. If empty, searches parent.")]
    public Slider targetSlider;

    [Tooltip("Sensitivity of the drag interaction.")]
    public float dragSensitivity = 1.0f;

    private XRSimpleInteractable _interactable;
    private IXRSelectInteractor _activeInteractor;
    private Vector3 _lastInteractorLocalPos;
    private RectTransform _sliderRect;

    void Awake()
    {
        _interactable = GetComponent<XRSimpleInteractable>();
        
        if (targetSlider == null)
            targetSlider = GetComponentInParent<Slider>();
            
        if (targetSlider != null)
            _sliderRect = targetSlider.GetComponent<RectTransform>();
    }

    void OnEnable()
    {
        _interactable.selectEntered.AddListener(OnSelectEntered);
        _interactable.selectExited.AddListener(OnSelectExited);
    }

    void OnDisable()
    {
        _interactable.selectEntered.RemoveListener(OnSelectEntered);
        _interactable.selectExited.RemoveListener(OnSelectExited);
    }

    private void OnSelectEntered(SelectEnterEventArgs args)
    {
        _activeInteractor = args.interactorObject;
        if (_sliderRect != null)
        {
            var attachT = _activeInteractor.GetAttachTransform(_interactable);
            _lastInteractorLocalPos = _sliderRect.InverseTransformPoint(attachT.position);
        }
    }

    private void OnSelectExited(SelectExitEventArgs args)
    {
        _activeInteractor = null;
    }

    void Update()
    {
        if (_activeInteractor == null || targetSlider == null || _sliderRect == null) return;

        var attachT = _activeInteractor.GetAttachTransform(_interactable);
        Vector3 currentLocalPos = _sliderRect.InverseTransformPoint(attachT.position);
        
        float deltaX = currentLocalPos.x - _lastInteractorLocalPos.x;
        
        if (Mathf.Abs(deltaX) > 0.0001f)
        {
            // The RectTransform width of the slider area (or the slider itself)
            float sliderWidth = _sliderRect.rect.width;
            if (sliderWidth > 0)
            {
                // The delta in percentage of the slider width
                float valueDelta = (deltaX / sliderWidth) * dragSensitivity;
                
                // Adjust for slider direction if necessary
                if (targetSlider.direction == Slider.Direction.RightToLeft)
                    valueDelta = -valueDelta;
                    
                targetSlider.value = Mathf.Clamp(targetSlider.value + valueDelta, targetSlider.minValue, targetSlider.maxValue);
            }
        }

        _lastInteractorLocalPos = currentLocalPos;
    }
}
