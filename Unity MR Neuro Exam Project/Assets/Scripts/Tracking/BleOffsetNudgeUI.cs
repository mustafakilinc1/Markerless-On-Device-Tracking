using TMPro;
using UnityEngine;
using UnityEngine.UI;

/// <summary>Runtime wiring for the BLE reference/nudge row cloned by CaptureToggleUI.</summary>
public class BleOffsetNudgeUI : MonoBehaviour
{
    private BleRangeCalibrator _calibrator;
    private Button _setReference;
    private Button _minusFive;
    private Button _minusOne;
    private Button _plusOne;
    private Button _plusFive;

    public void Configure(BleRangeCalibrator calibrator, Button setReference,
        Button minusFive, Button minusOne, Button plusOne, Button plusFive)
    {
        RemoveListeners();
        _calibrator = calibrator;
        _setReference = setReference;
        _minusFive = minusFive;
        _minusOne = minusOne;
        _plusOne = plusOne;
        _plusFive = plusFive;
        AddListeners();
    }

    private void OnDestroy() => RemoveListeners();

    private void AddListeners()
    {
        if (_setReference != null) _setReference.onClick.AddListener(SetReference);
        if (_minusFive != null) _minusFive.onClick.AddListener(MinusFive);
        if (_minusOne != null) _minusOne.onClick.AddListener(MinusOne);
        if (_plusOne != null) _plusOne.onClick.AddListener(PlusOne);
        if (_plusFive != null) _plusFive.onClick.AddListener(PlusFive);
    }

    private void RemoveListeners()
    {
        if (_setReference != null) _setReference.onClick.RemoveListener(SetReference);
        if (_minusFive != null) _minusFive.onClick.RemoveListener(MinusFive);
        if (_minusOne != null) _minusOne.onClick.RemoveListener(MinusOne);
        if (_plusOne != null) _plusOne.onClick.RemoveListener(PlusOne);
        if (_plusFive != null) _plusFive.onClick.RemoveListener(PlusFive);
    }

    private void SetReference() => _calibrator?.SetReferenceAngle();
    private void MinusFive() => _calibrator?.NudgeOffset(-5f);
    private void MinusOne() => _calibrator?.NudgeOffset(-1f);
    private void PlusOne() => _calibrator?.NudgeOffset(1f);
    private void PlusFive() => _calibrator?.NudgeOffset(5f);
}
