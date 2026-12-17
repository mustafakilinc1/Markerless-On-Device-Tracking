using TMPro;
using UnityEngine;
using UnityEngine.UI;

namespace Tracking
{
    /// <summary>
    /// "Track: Arm" / "Track: Leg" button in the Calibration Tools column (created by CaptureToggleUI).
    /// Each press toggles <see cref="LimbRigManager"/>, which retargets the single vision / BLE
    /// pipeline between the arm rig and the leg rig. Hidden when the scene has no leg rig.
    /// Keyboard L = button press: Editor shortcut, and on the headset
    /// `adb shell input keyevent KEYCODE_L` switches limbs without wearing it.
    /// </summary>
    public class LimbSwitchUI : MonoBehaviour
    {
        private Button _button;
        private TMP_Text _label;
        private float _nextRefresh;

        public void Configure(Button button, TMP_Text label)
        {
            if (_button != null) _button.onClick.RemoveListener(Toggle);
            _button = button;
            _label = label;
            if (_button != null) _button.onClick.AddListener(Toggle);
            Refresh();
        }

        private void OnEnable() => LimbRigManager.LimbChanged += OnLimbChanged;

        private void OnDisable() => LimbRigManager.LimbChanged -= OnLimbChanged;

        private void OnDestroy()
        {
            if (_button != null) _button.onClick.RemoveListener(Toggle);
        }

        private void OnLimbChanged(Limb _) => Refresh();

        private void Update()
        {
            var kb = UnityEngine.InputSystem.Keyboard.current;
            if (kb != null && kb.lKey.wasPressedThisFrame) Toggle();
            // F5 = write both limbs' calibration files now (adb: input keyevent KEYCODE_F5), so a
            // headset session can be pulled without reaching for the Save button.
            if (kb != null && kb.f5Key.wasPressedThisFrame)
            {
                LimbCalibrationStore.SaveAll("key F5");
                Debug.Log($"[LimbRig] F5: calibration files written to {LimbCalibrationStore.Dir}");
            }
            if (Time.unscaledTime < _nextRefresh) return;
            _nextRefresh = Time.unscaledTime + 0.5f; // catches a manager that appears after this UI
            Refresh();
        }

        private void Toggle()
        {
            var mgr = LimbRigManager.Instance;
            if (mgr == null || !mgr.HasLeg)
            {
                Debug.LogWarning("[LimbSwitchUI] No LimbRigManager / leg rig in this scene.");
                return;
            }
            mgr.Toggle();
            Refresh();
        }

        private void Refresh()
        {
            var mgr = LimbRigManager.Instance;
            bool available = mgr != null && mgr.HasLeg;
            if (_button != null)
            {
                _button.interactable = available;
                if (_button.gameObject.activeSelf != available) _button.gameObject.SetActive(available);
            }
            if (_label != null)
                _label.text = available && mgr.ActiveLimb == Limb.Leg ? "Track: Leg" : "Track: Arm";
        }
    }
}
