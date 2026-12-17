using System;
using System.Collections;
using System.IO;
using TMPro;
using UnityEngine;
using UnityEngine.UI;

namespace Tracking
{
    /// <summary>Session B run ledger. Completion means a sweep file exists, not that its fit passed.</summary>
    public class MeasurementSessionUI : MonoBehaviour
    {
        [SerializeField] private TMP_Text statusLabel;
        [SerializeField] private TMP_Text guidanceLabel;
        [SerializeField] private Button[] runButtons;
        [SerializeField] private Button startButton;
        [SerializeField] private Button cancelButton;
        [SerializeField] private Button conditionButton;
        [SerializeField] private Button lagButton;
        [SerializeField] private Button lagFixButton;

        public static readonly int[] ConditionIndices = { 0, 1, 0, 1, 2, 3 };
        public static readonly string[] Distances = { "close", "close", "far", "far", "close", "close" };
        [Serializable] public class RunRecord
        {
            public int run;
            public string condition, distance, startedUtc, endedUtc, sweepPath, result;
            public float learnedSigmaFloorDeg;
            public string status = "Pending";
        }
        [Serializable] public class SessionRecord
        {
            public string startedUtc;
            public string onnxSha256;
            public RunRecord[] runs = new RunRecord[6];
        }

        private SessionRecord _session;
        private VisionBleCalibrator _calibrator;
        private TrackingSessionConditions _conditions;
        private VisionLagRecorder _lag;
        private CaptureToggleUI _capture;
        private int _selected, _recording = -1;
        private float _nextRefresh;
        private string _manifestPath, _message = "Select run 1, stand at the close mark, then start.";
        public int SelectedRun => _selected;
        public SessionRecord Session => _session;

        public void Configure(TMP_Text status, TMP_Text guidance, Button[] runs,
            Button start, Button cancel, Button condition, Button lag, Button lagFix)
        {
            statusLabel = status; guidanceLabel = guidance; runButtons = runs;
            startButton = start; cancelButton = cancel; conditionButton = condition;
            lagButton = lag; lagFixButton = lagFix;
        }

        private IEnumerator Start()
        {
            // CaptureToggleUI creates the calibrator during Start; auto-created input owners
            // also need to finish Awake before this view binds to them.
            yield return null;
            _calibrator = FindFirstObjectByType<VisionBleCalibrator>();
            _conditions = FindFirstObjectByType<TrackingSessionConditions>();
            _lag = FindFirstObjectByType<VisionLagRecorder>();
            _capture = FindFirstObjectByType<CaptureToggleUI>();
            _session = new SessionRecord { startedUtc = DateTime.UtcNow.ToString("o"),
                onnxSha256 = _calibrator?.ModelOnnxSha256 };
            for (int i = 0; i < 6; i++)
            {
                var condition = TrackingSessionConditions.Conditions[ConditionIndices[i]];
                _session.runs[i] = new RunRecord { run = i + 1,
                    condition = condition.Label,
                    learnedSigmaFloorDeg = condition.LearnedSigmaFloorDeg ?? 0f,
                    distance = Distances[i] };
                int index = i;
                runButtons[i].onClick.AddListener(() => SelectRun(index));
            }
            startButton.onClick.AddListener(StartSelectedRun);
            cancelButton.onClick.AddListener(CancelRun);
            conditionButton.onClick.AddListener(NextCondition);
            lagButton.onClick.AddListener(ToggleLag);
            lagFixButton.onClick.AddListener(ToggleLagFix);
            if (_calibrator != null)
            {
                _calibrator.RecordingStarted += OnRecordingStarted;
                _calibrator.RecordingEnded += OnRecordingEnded;
            }
            Refresh();
        }

        public void SelectRun(int index)
        {
            if (_session == null || index < 0 || index >= 6 || Busy) return;
            _selected = index;
            _conditions?.Apply(ConditionIndices[index]);
            _message = $"Run {index + 1}: stand {Distances[index]} " +
                (Distances[index] == "close" ? "(0.35-0.45 m)." : "(0.55-0.65 m).");
            if (_session.runs[index].status == "Saved")
                _message = _session.runs[index].result + "\n" + Path.GetFileName(_session.runs[index].sweepPath);
            Refresh();
        }

        private bool Busy => (_calibrator != null && _calibrator.IsBusy) || (_lag != null && _lag.IsRecording);

        public void StartSelectedRun()
        {
            if (_session == null || _calibrator == null || Busy) return;
            if (_session.runs[_selected].status == "Saved")
            { _message = "This run is already saved. Select a pending or interrupted run."; Refresh(); return; }
            if (TrackingSessionConditions.TrackedCropOn)
            { _message = "Tracked crop is on: press the right thumbstick to turn it off for measurement runs."; Refresh(); return; }
            if (TrackingSessionConditions.ActiveLabel != _session.runs[_selected].condition)
            { _message = "Condition mismatch: select the run row to set its condition."; Refresh(); return; }
            if (_capture == null || !_capture.CaptureEnabled)
            { _message = "Turn Capture on before a measurement run."; Refresh(); return; }
            if (!_calibrator.BeginMeasurementSession() || !_calibrator.StartRecording())
                _message = _calibrator.MonitorStatus;
            Refresh();
        }

        private void OnRecordingStarted()
        {
            if (!_calibrator.MeasurementSession) return;
            _recording = _selected;
            var run = _session.runs[_recording];
            run.status = "Recording";
            run.startedUtc = DateTime.UtcNow.ToString("o");
            run.endedUtc = run.sweepPath = run.result = "";
            HeadsetSessionLog.RecordEvent("measurement_run_started", $"run={run.run},condition={run.condition},distance={run.distance}");
            if (_manifestPath == null)
                _manifestPath = Path.Combine(Application.persistentDataPath, "measurement_sessions",
                    $"session_B_{DateTime.UtcNow:yyyyMMdd_HHmmss_fff}.json");
            Save();
            Refresh();
        }

        private void OnRecordingEnded(string path, string result)
        {
            if (_recording < 0) return;
            var run = _session.runs[_recording];
            run.status = string.IsNullOrEmpty(path) ? "Interrupted" : "Saved";
            run.sweepPath = path;
            run.result = result;
            run.endedUtc = DateTime.UtcNow.ToString("o");
            HeadsetSessionLog.RecordEvent("measurement_run_ended", $"run={run.run},condition={run.condition},status={run.status}");
            _message = $"Run {_recording + 1}: {run.status}. {result}";
            _recording = -1;
            Save();
            Refresh();
        }

        private void Save()
        {
            if (_manifestPath == null) return;
            try
            {
                Directory.CreateDirectory(Path.GetDirectoryName(_manifestPath));
                string temporary = _manifestPath + ".tmp";
                File.WriteAllText(temporary, JsonUtility.ToJson(_session, true));
                if (File.Exists(_manifestPath)) File.Replace(temporary, _manifestPath, _manifestPath + ".bak");
                else
                {
                    File.Move(temporary, _manifestPath);
                    HeadsetSessionLog.RecordArtifact("measurement_ledger", _manifestPath);
                }
            }
            catch (Exception e) { Debug.LogException(e); _message = "Session ledger write failed; check storage. " + e.Message; }
        }

        public void CancelRun() => _calibrator?.CancelRecording();
        public void NextCondition() { _conditions?.Cycle(); Refresh(); }
        public void ToggleLag() { _lag?.Toggle(); Refresh(); }
        public void ToggleLagFix() { _lag?.ToggleLagFix(); Refresh(); }

        private void Update()
        {
            if (_session == null || Time.unscaledTime < _nextRefresh) return;
            _nextRefresh = Time.unscaledTime + 0.2f;
            Refresh();
        }

        private void Refresh()
        {
            if (_session == null || statusLabel == null) return;
            int saved = 0;
            for (int i = 0; i < 6; i++)
            {
                var run = _session.runs[i];
                if (run.status == "Saved") saved++;
                runButtons[i].interactable = !Busy;
                runButtons[i].GetComponentInChildren<TMP_Text>(true).text =
                    $"{(i == _selected ? "> " : "")}{i + 1}   {run.condition}   |   {run.distance}   |   {run.status}";
            }
            string lagState = _lag != null && _lag.IsRecording
                ? $"REC {Time.realtimeSinceStartup - _lag.RecordingStartedAt:F0}s / fix {(_lag.LagFixOn ? "ON" : "OFF")}" : "stopped";
            statusLabel.text = $"<b>{saved}/6 sweeps saved   |   Condition {TrackingSessionConditions.ActiveLabel}</b>\n" +
                $"X: lag {lagState}   |   Capture {(_capture != null && _capture.CaptureEnabled ? "ON" : "OFF")}";
            string progress = _recording >= 0
                ? $"<b>Run {_recording + 1}: {_calibrator.RecordingElapsed:F0}/{_calibrator.RecordingDuration:F0}s - " +
                    (_calibrator.RecordingElapsed >= _calibrator.FitDuration ? "HOLDOUT: keep moving both ways" : "FIT: slow + fast sweeps, then holds") + "</b>\n"
                : "";
            var selected = _session.runs[_selected];
            string floor = selected.learnedSigmaFloorDeg > 0f
                ? $"Fused sigma floor: {selected.learnedSigmaFloorDeg:g} deg.\n" : "";
            string timing = DateTime.TryParse(selected.startedUtc, out DateTime started)
                ? $"Run {_selected + 1} started {started.ToLocalTime():HH:mm:ss} | {selected.status}\n" : "";
            guidanceLabel.text = progress + timing + _message + "\n" + floor +
                "Slow sweep, fast sweep; hold 0, -30, -60, -90, -110 deg for 3-5s.\n" +
                "Move both ways through the last 30s. Keep head at mark; hands off.\n" +
                "Saved = file collected, even if rejected. Results are never applied.";
            startButton.interactable = !Busy && _session.runs[_selected].status != "Saved";
            cancelButton.interactable = _recording >= 0;
            conditionButton.interactable = !Busy;
            lagButton.interactable = _calibrator == null || !_calibrator.IsBusy;
            lagFixButton.interactable = _lag != null && _lag.IsRecording;
            startButton.GetComponentInChildren<TMP_Text>(true).text = $"Start run {_selected + 1}";
        }

        private void OnDestroy()
        {
            if (_calibrator != null)
            {
                _calibrator.RecordingStarted -= OnRecordingStarted;
                _calibrator.RecordingEnded -= OnRecordingEnded;
            }
        }
    }
}
