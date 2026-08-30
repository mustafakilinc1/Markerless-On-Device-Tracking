using System;
using System.Text;
using TMPro;
using UnityEngine;

namespace Tracking
{
    /// <summary>
    /// Compact headset-readable calibration dashboard with a bounded transition history.
    /// The latest metrics remain visible after Apply, unlike the action button label.
    /// </summary>
    public sealed class VisionCalibrationLogMonitor : MonoBehaviour
    {
        private const int HistoryCapacity = 4;
        private const float RefreshIntervalSec = 0.25f;
        private const int MaxEventCharacters = 220;

        [SerializeField] private VisionBleCalibrator calibrator;
        [SerializeField] private TMP_Text monitorText;

        private readonly string[] _history = new string[HistoryCapacity];
        private readonly StringBuilder _builder = new StringBuilder(1024);
        private int _historyCount;
        private int _historyHead;
        private int _lastState = -1;
        private float _nextRefresh;

        public void Configure(VisionBleCalibrator source, TMP_Text label)
        {
            calibrator = source;
            monitorText = label;
            _lastState = -1;
            RefreshMonitor();
        }

        private void Awake()
        {
            if (calibrator == null)
                calibrator = FindFirstObjectByType<VisionBleCalibrator>();
        }

        private void OnEnable()
        {
            _nextRefresh = 0f;
            _lastState = -1;
        }

        private void Update()
        {
            if (Time.unscaledTime < _nextRefresh) return;
            _nextRefresh = Time.unscaledTime + RefreshIntervalSec;
            RefreshMonitor();
        }

        private void RefreshMonitor()
        {
            if (monitorText == null) return;
            if (calibrator == null)
            {
                calibrator = FindFirstObjectByType<VisionBleCalibrator>();
                if (calibrator == null)
                {
                    monitorText.text = "VISION CALIBRATION\nWaiting for calibrator...";
                    return;
                }
            }

            int currentState = (int)calibrator.State;
            if (currentState != _lastState)
            {
                AddTransition(calibrator.State, calibrator.MonitorStatus);
                _lastState = currentState;
            }

            _builder.Clear();
            _builder.Append("<b>VISION CALIBRATION</b>\n");
            _builder.Append(calibrator.MonitorStatus);
            if (_historyCount > 1)
            {
                _builder.Append("\n<b>Recent</b>");
                int first = (_historyHead - _historyCount + HistoryCapacity) % HistoryCapacity;
                for (int i = 0; i < _historyCount - 1; i++)
                {
                    int index = (first + i) % HistoryCapacity;
                    _builder.Append('\n').Append(_history[index]);
                }
            }
            monitorText.text = _builder.ToString();
        }

        private void AddTransition(VisionBleCalibrator.CalibrationState newState, string status)
        {
            string compact = status.Replace('\n', ' ');
            if (compact.Length > MaxEventCharacters)
                compact = compact.Substring(0, MaxEventCharacters - 1) + "…";

            _history[_historyHead] = $"[{DateTime.Now:HH:mm:ss}] {newState}: {compact}";
            _historyHead = (_historyHead + 1) % HistoryCapacity;
            _historyCount = Mathf.Min(_historyCount + 1, HistoryCapacity);
        }
    }
}
