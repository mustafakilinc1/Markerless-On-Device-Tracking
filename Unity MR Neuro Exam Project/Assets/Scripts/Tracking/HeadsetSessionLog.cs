using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Text;
using System.Threading;
using UnityEngine;
using UnityEngine.SceneManagement;
using Stopwatch = System.Diagnostics.Stopwatch;

namespace Tracking
{
    /// <summary>One structured telemetry directory per player launch or Editor Play session.</summary>
    [DefaultExecutionOrder(1001)]
    internal sealed class HeadsetSessionLog : MonoBehaviour
    {
        private static HeadsetSessionLog _instance;
        private static SessionWriter _writer;
        private static string _dataPath;
        private static string _sessionId, _sessionDir;

        private TelemetrySplatAvatarController _arm;
        private KalmanPoseFusion _fusion;
        private ForearmKeypointDetector _detector;
        private CameraFrameProvider _camera;
        private double _nextResolve, _windowStart;
        private int _windowFrames;
        private float _worstFrameMs;
        private ForearmKeypointDetector.PerfTotals _previousTotals;

        public static bool IsRecording => Volatile.Read(ref _writer)?.Accepting == true;
        /// <summary>Id and absolute directory of the running session (null before it starts).</summary>
        public static string SessionId => _sessionId;
        public static string SessionDir => _sessionDir;
        /// <summary>Asks the writer thread to flush buffered rows to disk soon.</summary>
        public static void Flush() => Volatile.Read(ref _writer)?.RequestFlush();

        [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.BeforeSceneLoad)]
        private static void StartSession()
        {
            if (_instance != null) return;
            var owner = new GameObject(nameof(HeadsetSessionLog));
            DontDestroyOnLoad(owner);
            owner.AddComponent<HeadsetSessionLog>();
        }

        [Serializable]
        private sealed class Manifest
        {
            public int schema_version = 1;
            public string session_id, started_utc, app_id, app_version, build_guid;
            public string unity_version, device_model, os, graphics_api, gpu;
            public double started_realtime_s;
            public int target_frame_rate;
            public long max_telemetry_bytes;
        }

        private void Awake()
        {
            _instance = this;
            _dataPath = Application.persistentDataPath;
            DateTime utc = DateTime.UtcNow;
            double realtime = Time.realtimeSinceStartupAsDouble;
            string id = $"session_{utc:yyyyMMdd_HHmmss_fff}Z_{Guid.NewGuid():N}";
            var manifest = new Manifest
            {
                session_id = id, started_utc = utc.ToString("o"), started_realtime_s = realtime,
                app_id = Application.identifier, app_version = Application.version,
                build_guid = Application.buildGUID, unity_version = Application.unityVersion,
                device_model = SystemInfo.deviceModel, os = SystemInfo.operatingSystem,
                graphics_api = SystemInfo.graphicsDeviceType.ToString(), gpu = SystemInfo.graphicsDeviceName,
                target_frame_rate = Application.targetFrameRate, max_telemetry_bytes = SessionWriter.ByteBudget,
            };
            string path = Path.Combine(_dataPath, "headset_sessions", id);
            _sessionId = id; _sessionDir = path;
            _writer = new SessionWriter(path, JsonUtility.ToJson(manifest, true), realtime);
            SceneManager.sceneLoaded += OnSceneLoaded;
            Application.logMessageReceivedThreaded += OnUnityLog;
            RecordEvent("session_start", id);
            LimbRigManager.LimbChanged += OnLimbChanged;
            Debug.Log($"[HeadsetSessionLog] Recording to {path}");
        }

        public static void Record(string fileName, string columns, params object[] values) =>
            Volatile.Read(ref _writer)?.Enqueue(fileName, columns, values);

        public static void RecordEvent(string kind, string detail)
        {
            if (!IsRecording) return;
            Record("events.csv", "t,kind,detail,stack",
                Time.realtimeSinceStartupAsDouble, kind, detail, null);
        }

        private void OnLimbChanged(Limb limb)
        {
            _arm = TelemetrySplatAvatarController.Active;
            RecordEvent("limb_changed", limb.ToString().ToLowerInvariant());
        }

        public static void RecordArtifact(string category, string path)
        {
            if (!IsRecording || string.IsNullOrEmpty(path)) return;
            string root = _dataPath.TrimEnd('/', '\\') + "/";
            string normalized = path.Replace('\\', '/');
            if (normalized.StartsWith(root.Replace('\\', '/'), StringComparison.Ordinal))
                normalized = normalized.Substring(root.Length);
            Record("artifacts.csv", "t,category,path",
                Time.realtimeSinceStartupAsDouble, category, normalized);
        }

        private static void OnUnityLog(string message, string stack, LogType type)
        {
            var writer = Volatile.Read(ref _writer);
            if (writer?.Accepting != true) return;
            writer.Enqueue("events.csv", "t,kind,detail,stack", new object[]
            {
                writer.Realtime, type.ToString(), message,
                type == LogType.Log ? null : stack
            });
        }

        public static void RecordBle(ArmSensorData data, double arrival, double measurement, int packets, BLEConnectionState state)
        {
            var arm = _instance?._arm;
            bool hasMapping = arm != null;
            var mapping = BleAngleMapping.FromController(arm);
            BleAngleMapping.ToModelSpace(data.flexAngle, in mapping, out float unclamped, out float clamped);
            Record("ble.csv",
                "arrival_t,measurement_t,packet_count,state,has_device_time,sequence,device_time_us,raw_deg,force_n,velocity_dps,has_mapping,multiplier,offset_deg,nudge_deg,min_deg,max_deg,model_deg,clamped_deg",
                arrival, measurement, packets, state, data.hasDeviceTime,
                data.hasDeviceTime ? (object)data.sequence : null,
                data.hasDeviceTime ? (object)data.deviceTimeMicros : null,
                data.flexAngle, data.force, data.velocity, hasMapping,
                hasMapping ? mapping.Multiplier : float.NaN, hasMapping ? mapping.Offset : float.NaN,
                hasMapping ? mapping.ManualNudgeDeg : float.NaN, hasMapping ? mapping.MinLimitDeg : float.NaN,
                hasMapping ? mapping.MaxLimitDeg : float.NaN, hasMapping ? unclamped : float.NaN,
                hasMapping ? clamped : float.NaN);
        }

        private void OnSceneLoaded(Scene scene, LoadSceneMode mode)
        {
            ResolveSources();
            RecordEvent("scene_loaded", scene.path);
        }

        private void ResolveSources()
        {
            _arm = TelemetrySplatAvatarController.Active;
            _fusion = FindFirstObjectByType<KalmanPoseFusion>();
            var detector = FindFirstObjectByType<ForearmKeypointDetector>();
            if (_detector != detector) _previousTotals = detector != null ? detector.Totals : default;
            _detector = detector;
            _camera = FindFirstObjectByType<CameraFrameProvider>();
        }

        private void LateUpdate()
        {
            if (!IsRecording)
            {
                string failure = _writer?.Failure;
                if (failure != null)
                {
                    Debug.LogWarning($"[HeadsetSessionLog] Logging stopped: {failure}");
                    StopSession();
                }
                return;
            }

            double now = Time.realtimeSinceStartupAsDouble;
            if (now >= _nextResolve && (_arm == null || _fusion == null || _detector == null || _camera == null))
            {
                _nextResolve = now + 1;
                ResolveSources();
            }

            bool vision = _fusion != null && _fusion.IsVisionTracking;
            bool capture = _detector != null && _detector.CaptureEnabled;
            if (_fusion != null)
            {
                Vector3 p = _fusion.FusedPosition;
                Quaternion q = _fusion.FusedRotation;
                Record("pose.csv",
                    "t,app_frame,condition,routing,vision_on,tracking,ble_fresh,display_source,displayed_deg,filtered_deg,filtered_rate_dps,hinge_covariance,vision_ble_latency_offset_s,x,y,z,qx,qy,qz,qw",
                    now, Time.frameCount, TrackingSessionConditions.ActiveLabel, _fusion.RoutingMode,
                    vision, _fusion.IsTracking, _arm != null && _arm.HasFreshBleData,
                    _arm != null ? (object)_arm.ActiveHingeSource : null,
                    _arm != null ? _arm.CurrentAngle : float.NaN, _fusion.FusedHingeAngle,
                    _fusion.FusedHingeVelocity, _fusion.HingeCovariance, _fusion.VisionBleLatencyOffsetSec,
                    p.x, p.y, p.z, q.x, q.y, q.z, q.w);
            }

            if (_windowStart == 0) _windowStart = now;
            _windowFrames++;
            _worstFrameMs = Mathf.Max(_worstFrameMs, Time.unscaledDeltaTime * 1000f);
            double span = now - _windowStart;
            if (span < 1) return;
            var totals = _detector != null ? _detector.Totals : default;
            int completions = totals.Completions - _previousTotals.Completions;
            int dispatches = totals.Dispatches - _previousTotals.Dispatches;
            Record("performance.csv",
                "start_t,end_t,app_frames,app_fps,worst_frame_ms,dispatches,completions,det_per_s,wait_ms,infer_ms,e2e_ms,infer_frames,last_camera_lag_ms,cap_det_per_s,vision_on,capture_on,condition",
                _windowStart, now, _windowFrames, _windowFrames / span, _worstFrameMs,
                dispatches, completions, completions / span,
                dispatches > 0 ? (totals.SumWaitMs - _previousTotals.SumWaitMs) / dispatches : double.NaN,
                completions > 0 ? (totals.SumInferMs - _previousTotals.SumInferMs) / completions : double.NaN,
                completions > 0 ? (totals.SumE2eMs - _previousTotals.SumE2eMs) / completions : double.NaN,
                completions > 0 ? (totals.SumInferFrames - _previousTotals.SumInferFrames) / completions : double.NaN,
                _camera != null ? _camera.LastCameraLagMs : float.NaN,
                _detector != null ? _detector.MaxDetectionsPerSecond : float.NaN,
                vision, capture, TrackingSessionConditions.ActiveLabel);
            _previousTotals = totals;
            _windowStart = now;
            _windowFrames = 0;
            _worstFrameMs = 0f;
        }

        private void OnApplicationPause(bool paused)
        {
            RecordEvent(paused ? "app_paused" : "app_resumed", "");
            if (paused) _writer?.RequestFlush();
            _windowStart = 0;
            _windowFrames = 0;
            _worstFrameMs = 0f;
            _previousTotals = _detector != null ? _detector.Totals : default;
        }

        private void OnApplicationFocus(bool focused)
        {
            RecordEvent(focused ? "focus_gained" : "focus_lost", "");
            if (!focused) _writer?.RequestFlush();
        }

        private void OnApplicationQuit() => StopSession();
        private void OnDestroy() => StopSession();

        private void StopSession()
        {
            if (_instance != this) return;
            RecordEvent("session_stop", "");
            Application.logMessageReceivedThreaded -= OnUnityLog;
            SceneManager.sceneLoaded -= OnSceneLoaded;
            var writer = Interlocked.Exchange(ref _writer, null);
            _instance = null;
            writer?.Stop();
        }

        private sealed class SessionWriter
        {
            public const long ByteBudget = 256L * 1024 * 1024;
            private const int QueueCapacity = 4096;
            private static readonly Encoding Utf8 = new UTF8Encoding(false);
            private readonly BlockingCollection<Row> _queue = new BlockingCollection<Row>(QueueCapacity);
            private readonly Stopwatch _clock = Stopwatch.StartNew();
            private readonly double _startRealtime;
            private readonly Thread _thread;
            private readonly string _path, _manifest;
            private long _queueDrops, _budgetDrops, _bytes;
            private int _flush, _budgetReached;
            private string _failure;

            private readonly struct Row
            {
                public readonly string File, Header;
                public readonly object[] Values;
                public Row(string file, string header, object[] values) =>
                    (File, Header, Values) = (file, header, values);
            }

            public string Failure => Volatile.Read(ref _failure);
            public bool Accepting => Failure == null && !_queue.IsAddingCompleted && Volatile.Read(ref _budgetReached) == 0;
            public double Realtime => _startRealtime + _clock.Elapsed.TotalSeconds;

            public SessionWriter(string path, string manifest, double startRealtime)
            {
                _path = path;
                _manifest = manifest;
                _startRealtime = startRealtime;
                _thread = new Thread(WriteLoop) { IsBackground = true, Name = "Headset telemetry" };
                _thread.Start();
            }

            public void Enqueue(string file, string header, object[] values)
            {
                if (!Accepting) return;
                try
                {
                    if (!_queue.TryAdd(new Row(file, header, values))) Interlocked.Increment(ref _queueDrops);
                }
                catch (InvalidOperationException) { /* Quit can close the queue during a threaded log callback. */ }
            }

            public void RequestFlush() => Interlocked.Exchange(ref _flush, 1);

            public void Stop()
            {
                _queue.CompleteAdding();
                // Normal shutdown gives the background writer time to finish without
                // holding up Play Mode or the Quest lifecycle indefinitely.
                _thread.Join(750);
            }

            private void WriteLoop()
            {
                var files = new Dictionary<string, StreamWriter>();
                var line = new StringBuilder(512);
                try
                {
                    Directory.CreateDirectory(_path);
                    File.WriteAllText(Path.Combine(_path, "manifest.json"), _manifest, Utf8);
                    using var status = new StreamWriter(Path.Combine(_path, "writer_status.csv"), false, Utf8);
                    status.WriteLine("t,queued_rows,queue_drops,budget_drops,bytes,budget_reached,closed");
                    double lastFlush = 0;
                    while (!_queue.IsCompleted)
                    {
                        if (_queue.TryTake(out Row row, 200))
                        {
                            line.Clear();
                            for (int i = 0; i < row.Values.Length; i++)
                            {
                                if (i > 0) line.Append(',');
                                AppendCsv(line, row.Values[i]);
                            }
                            string value = line.ToString();
                            int rowBytes = Utf8.GetByteCount(value) + 1;
                            bool newFile = !files.TryGetValue(row.File, out StreamWriter file);
                            int headerBytes = newFile ? Utf8.GetByteCount(row.Header) + 1 : 0;
                            if (_bytes + rowBytes + headerBytes > ByteBudget || _budgetReached != 0)
                            {
                                Volatile.Write(ref _budgetReached, 1);
                                _budgetDrops++;
                            }
                            else
                            {
                                if (newFile)
                                {
                                    file = new StreamWriter(Path.Combine(_path, row.File), false, Utf8) { NewLine = "\n" };
                                    files.Add(row.File, file);
                                    file.WriteLine(row.Header);
                                }
                                file.WriteLine(value);
                                _bytes += rowBytes + headerBytes;
                            }
                        }
                        if (Interlocked.Exchange(ref _flush, 0) != 0 || _clock.Elapsed.TotalSeconds - lastFlush >= 2)
                        {
                            Flush(files, status, false);
                            lastFlush = _clock.Elapsed.TotalSeconds;
                        }
                    }
                    Flush(files, status, true);
                }
                catch (Exception e) { Volatile.Write(ref _failure, e.Message); }
                finally
                {
                    foreach (var file in files.Values)
                    {
                        try { file.Dispose(); }
                        catch (Exception e) { Volatile.Write(ref _failure, e.Message); }
                    }
                }
            }

            private void Flush(Dictionary<string, StreamWriter> files, StreamWriter status, bool closed)
            {
                foreach (var file in files.Values) file.Flush();
                status.WriteLine(FormattableString.Invariant(
                    $"{Realtime:R},{_queue.Count},{Interlocked.Read(ref _queueDrops)},{_budgetDrops},{_bytes},{_budgetReached},{(closed ? 1 : 0)}"));
                status.Flush();
            }

            private static void AppendCsv(StringBuilder line, object value)
            {
                if (value == null) return;
                if (value is bool boolean) { line.Append(boolean ? '1' : '0'); return; }
                string text = value switch
                {
                    float f => f.ToString("R", CultureInfo.InvariantCulture),
                    double d => d.ToString("R", CultureInfo.InvariantCulture),
                    IFormattable formattable => formattable.ToString(null, CultureInfo.InvariantCulture),
                    _ => value.ToString(),
                };
                if (text.IndexOf(',') < 0 && text.IndexOf('"') < 0 && text.IndexOf('\r') < 0 && text.IndexOf('\n') < 0)
                { line.Append(text); return; }
                line.Append('"').Append(text.Replace("\"", "\"\"")).Append('"');
            }
        }
    }
}
