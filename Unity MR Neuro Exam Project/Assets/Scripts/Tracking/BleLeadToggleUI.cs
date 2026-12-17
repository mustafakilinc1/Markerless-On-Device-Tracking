using TMPro;
using UnityEngine;
using UnityEngine.UI;

namespace Tracking
{
    /// <summary>
    /// "BLE Lead: Off / On (30 ms)" button in the Calibration Tools column (created by
    /// CaptureToggleUI). Toggles TelemetrySplatAvatarController.bleLeadCompensation on every
    /// controller in the scene. The choice persists in PlayerPrefs and is applied on start.
    /// </summary>
    public class BleLeadToggleUI : MonoBehaviour
    {
        private const string PrefKey = "MRTrainer.BleLeadCompensation";

        private Button _button;
        private TMP_Text _label;
        private bool _enabled;
        private bool _applied;
        private float _nextRefresh;

        public void Configure(Button button, TMP_Text label)
        {
            if (_button != null) _button.onClick.RemoveListener(Toggle);
            _button = button;
            _label = label;
            if (_button != null) _button.onClick.AddListener(Toggle);
            _enabled = PlayerPrefs.GetInt(PrefKey, 0) != 0;
            Apply();
            Refresh();
        }

        private void OnDestroy()
        {
            if (_button != null) _button.onClick.RemoveListener(Toggle);
        }

        private void Update()
        {
            // Re-apply periodically so controllers that appear after start also get the saved choice.
            if (Time.unscaledTime < _nextRefresh) return;
            _nextRefresh = Time.unscaledTime + 1f;
            Apply();
            Refresh();
        }

        private void Toggle()
        {
            _enabled = !_enabled;
            PlayerPrefs.SetInt(PrefKey, _enabled ? 1 : 0);
            PlayerPrefs.Save();
            Apply();
            Refresh();
            Debug.Log($"[BleLead] bleLeadCompensation = {(_enabled ? "ON" : "OFF")}");
        }

        private void Apply()
        {
            var controllers = FindObjectsByType<TelemetrySplatAvatarController>(FindObjectsSortMode.None);
            foreach (var c in controllers) c.bleLeadCompensation = _enabled;
            if (!_applied && controllers.Length > 0)
            {
                _applied = true;
                Debug.Log($"[BleLead] Applied saved setting {(_enabled ? "ON" : "OFF")} to {controllers.Length} controller(s).");
            }
        }

        private void Refresh()
        {
            if (_label == null) return;
            var controllers = FindObjectsByType<TelemetrySplatAvatarController>(FindObjectsSortMode.None);
            if (controllers.Length == 0) { _label.text = "BLE Lead: (no avatar)"; return; }
            _label.text = _enabled
                ? $"BLE Lead: On ({Mathf.RoundToInt(controllers[0].bleLeadSec * 1000f)} ms)"
                : "BLE Lead: Off";
        }
    }
}
