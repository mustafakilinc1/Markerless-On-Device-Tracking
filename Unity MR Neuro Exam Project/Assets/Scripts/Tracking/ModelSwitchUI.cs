using System;
using TMPro;
using UnityEngine;
using UnityEngine.UI;

namespace Tracking
{
    /// <summary>
    /// "Model: …" button in the Calibration Tools column (created by CaptureToggleUI). Each press
    /// cycles every ForearmKeypointDetector through ForearmKeypointDetector.SwitchableModels
    /// (teacher ft_016, Quest 3 students ft_017 / ft_018). The label shows the model that serves
    /// detections and its engine: qinfer, or Sentis (a model without a qinfer export, the Editor,
    /// or while the qinfer session for the new model is still being created). Keyboard M also cycles.
    /// </summary>
    public class ModelSwitchUI : MonoBehaviour
    {
        private Button _button;
        private TMP_Text _label;
        private TMP_Text _latency;
        private float _nextRefresh;

        public void Configure(Button button, TMP_Text label, TMP_Text latency = null)
        {
            _latency = latency;
            if (_button != null) _button.onClick.RemoveListener(Cycle);
            _button = button;
            _label = label;
            if (_button != null) _button.onClick.AddListener(Cycle);
            Refresh();
        }

        private void OnEnable() { ForearmKeypointDetector.ModelChanged += OnModelChanged; LimbRigManager.LimbChanged += OnLimbChanged; }

        private void OnDisable() { ForearmKeypointDetector.ModelChanged -= OnModelChanged; LimbRigManager.LimbChanged -= OnLimbChanged; }

        private void OnLimbChanged(Limb _) => Refresh();

        private void OnDestroy()
        {
            if (_button != null) _button.onClick.RemoveListener(Cycle);
        }

        private void OnModelChanged(ForearmKeypointDetector _) => Refresh();

        private void Update()
        {
            // The pending -> active transition and the qinfer session coming up raise ModelChanged;
            // the slow poll only catches detectors that appear later.
            // Keyboard M = button press: Editor shortcut, and on the headset `adb shell input keyevent
            // KEYCODE_M` lets a device test cycle models without wearing it.
            var kb = UnityEngine.InputSystem.Keyboard.current;
            if (kb != null && kb.mKey.wasPressedThisFrame) Cycle();
            if (Time.unscaledTime < _nextRefresh) return;
            _nextRefresh = Time.unscaledTime + 0.5f;
            Refresh();
        }

        private static ForearmKeypointDetector[] Detectors() =>
            FindObjectsByType<ForearmKeypointDetector>(FindObjectsSortMode.None);

        private void Cycle()
        {
            var detectors = Detectors();
            if (detectors.Length == 0) return;
            var lead = detectors[0];
            string current = lead.PendingModelName ?? lead.ActiveModelName;
            string[] models = ForearmKeypointDetector.ModelsFor(LimbRigManager.CurrentLimb);
            string next = models[(Array.IndexOf(models, current) + 1) % models.Length]; // not in list (limb just switched) -> index 0
            foreach (var d in detectors) d.RequestModel(next);
            Debug.Log($"[ModelSwitchUI] Requested model {next} on {detectors.Length} detector(s).");
            Refresh();
        }

        private void RefreshLatency(ForearmKeypointDetector d)
        {
            if (_latency == null) return;
            if (d == null || float.IsNaN(d.UiE2eMs))
            {
                _latency.text = "<b>LATENCY</b>\nWaiting for detections...";
                return;
            }
            static string Ms(float v) => float.IsNaN(v) ? "n/a" : $"{v:F0} ms";
            bool stale = Time.realtimeSinceStartup - d.UiLatencyUpdatedAt > 2f;
            string cam = CamDirect.Direct ? "direct" : "MRUK";
            _latency.text = $"<b>LATENCY</b> ({cam}{(stale ? ", no recent detections" : "")})\n" +
                $"Sensor→result {Ms(d.UiSensorToResultMs)}   E2E {Ms(d.UiE2eMs)}   Sensor→app {Ms(d.UiCameraLagMs)}";
        }

        private static string LimbTag() => LimbRigManager.Instance != null ? LimbRigManager.CurrentLimb + " " : "";

        private void Refresh()
        {
            var all = _latency != null ? Detectors() : null;
            RefreshLatency(all != null && all.Length > 0 ? all[0] : null);
            if (_label == null) return;
            var detectors = Detectors();
            if (detectors.Length == 0) { _label.text = "Model: (no detector)"; return; }
            var d = detectors[0];
            if (d.PendingModelName != null)
            {
                _label.text = $"{LimbTag()}Model: {d.PendingModelName} (switching...)";
                return;
            }
            string engine = d.QinferActive ? "qinfer"
                : d.ActiveModelHasQinfer && Application.platform == RuntimePlatform.Android ? "Sentis, qinfer starting" : "Sentis";
            if (d.QinferActive && d.ActiveEngineName.Contains("untuned")) engine = "qinfer, untuned";
            _label.text = $"{LimbTag()}Model: {d.ActiveModelName} ({engine})";
        }
    }
}
