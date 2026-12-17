using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Reflection;
using System.Text;
using System.Threading;
using Tracking;
using UnityEngine;
using UnityEngine.SceneManagement;

namespace Experiment
{
    /// <summary>One command waiting for the main thread (or for an async snapshot).</summary>
    public sealed class BridgeRequest
    {
        public Dictionary<string, object> Args;
        public readonly ManualResetEventSlim Done = new ManualResetEventSlim(false);
        public Dictionary<string, object> Fields = new Dictionary<string, object>();
        public string Error;

        public void Ok(Dictionary<string, object> fields = null)
        {
            if (fields != null) Fields = fields;
            Done.Set();
        }

        public void Fail(string error)
        {
            Error = error;
            Done.Set();
        }
    }

    /// <summary>
    /// TCP bridge on port 47811 (SPEC section 3): newline-delimited JSON, one request per line.
    /// The socket threads never touch Unity objects; ping is answered on the socket thread, every
    /// other command is queued to the main thread (Update) and the socket thread waits for it.
    /// </summary>
    [DefaultExecutionOrder(-100)]
    public sealed class ExperimentBridge : MonoBehaviour
    {
        public const int Port = 47811;
        private const int CommandTimeoutMs = 25000;
        private static readonly string[] CommandNames =
        {
            "ping", "status", "mark", "set_condition", "set_tracked_crop", "get", "set", "luma",
            "snapshot", "dump", "flush", "commands", "quit", "vision",
        };

        public static ExperimentBridge Instance { get; private set; }
        public static bool Connected => Volatile.Read(ref _clients) > 0;
        public static string LastCommand { get; private set; } = "-";

        private static int _clients;
        private static int _appFrame;
        private static long _commandCount;

        private readonly ConcurrentQueue<BridgeRequest> _queue = new ConcurrentQueue<BridgeRequest>();
        private TcpListener _listener;
        private Thread _acceptThread;
        private volatile bool _stop;
        private double _nextSync, _nextWatchdog, _fpsSmoothed = 60;
        private ForearmKeypointDetector _detector;
        private int _detections;
        private LastDetection _last;
        private bool _hasLast;
        private ExperimentLuminanceProbe _luma => _lumaC != null ? _lumaC : (_lumaC = GetComponent<ExperimentLuminanceProbe>());
        private ExperimentLuminanceProbe _lumaC;
        private ExperimentSnapshots _snaps => _snapsC != null ? _snapsC : (_snapsC = GetComponent<ExperimentSnapshots>());
        private ExperimentSnapshots _snapsC;

        private struct LastDetection
        {
            public double Realtime;
            public float Angle, AngleConf, TipConf, MidConf, HingeConf;
            public bool AngleAvailable;
        }

        private void Awake()
        {
            Instance = this;
            StartListener();
        }

        private void OnDestroy()
        {
            if (Instance == this) Instance = null;
            Shutdown();
            if (_detector != null) _detector.OnForearmDetected -= OnDetection;
        }

        private void OnApplicationPause(bool paused)
        {
            if (!paused) EnsureListener();
        }

        private void OnApplicationFocus(bool focused)
        {
            if (focused) EnsureListener();
        }

        private void OnApplicationQuit() => Shutdown();

        private void Shutdown()
        {
            _stop = true;
            try { _listener?.Stop(); } catch { }
        }

        // ── Listener ────────────────────────────────────────────────

        private void StartListener()
        {
            _stop = false;
            _acceptThread = new Thread(AcceptLoop) { IsBackground = true, Name = "ExperimentBridge accept" };
            _acceptThread.Start();
        }

        private void EnsureListener()
        {
            if (_stop) return;
            if (_acceptThread == null || !_acceptThread.IsAlive) StartListener();
        }

        private void AcceptLoop()
        {
            while (!_stop)
            {
                TcpListener listener = null;
                try
                {
                    listener = new TcpListener(IPAddress.Any, Port);
                    listener.Server.SetSocketOption(SocketOptionLevel.Socket, SocketOptionName.ReuseAddress, true);
                    listener.Start(4);
                    _listener = listener;
                    UnityEngine.Debug.Log($"[ExperimentBridge] Listening on {Port}");
                    while (!_stop)
                    {
                        TcpClient client = listener.AcceptTcpClient();
                        var t = new Thread(() => ClientLoop(client)) { IsBackground = true, Name = "ExperimentBridge client" };
                        t.Start();
                    }
                }
                catch (Exception e)
                {
                    if (!_stop) UnityEngine.Debug.LogWarning($"[ExperimentBridge] listener error, retrying: {e.Message}");
                }
                finally
                {
                    try { listener?.Stop(); } catch { }
                }
                if (!_stop) Thread.Sleep(1000);
            }
        }

        private void ClientLoop(TcpClient client)
        {
            Interlocked.Increment(ref _clients);
            try
            {
                client.NoDelay = true;
                using (client)
                using (var stream = client.GetStream())
                using (var reader = new StreamReader(stream, new UTF8Encoding(false)))
                {
                    string line;
                    while (!_stop && (line = reader.ReadLine()) != null)
                    {
                        if (line.Length == 0) continue;
                        // The reader may have buffered the whole line before this timestamp; ping accuracy
                        // is bounded by the time between the OS delivering the line and this call.
                        string reply = Handle(line);
                        byte[] bytes = Encoding.UTF8.GetBytes(reply + "\n");
                        stream.Write(bytes, 0, bytes.Length);
                    }
                }
            }
            catch (Exception e)
            {
                if (!_stop) UnityEngine.Debug.Log($"[ExperimentBridge] client closed: {e.Message}");
            }
            finally
            {
                Interlocked.Decrement(ref _clients);
            }
        }

        // Runs on the socket thread.
        private string Handle(string line)
        {
            object idValue = null;
            Dictionary<string, object> args;
            try
            {
                args = ExperimentJson.Parse(line) as Dictionary<string, object>;
                if (args == null) return Fail(null, "request must be a JSON object");
                args.TryGetValue("id", out idValue);
            }
            catch (Exception e)
            {
                return Fail(null, "bad json: " + e.Message);
            }

            string cmd = ExperimentJson.Str(args, "cmd", "");
            if (cmd == "ping")
            {
                long ns = ExperimentClock.UtcNs;
                double rt = ExperimentClock.RealtimeNow();
                return Compose(idValue, true, new Dictionary<string, object>
                {
                    ["dev_utc_ns"] = ns, ["dev_realtime_s"] = rt, ["app_frame"] = Volatile.Read(ref _appFrame),
                }, null);
            }
            if (cmd == "commands")
                return Compose(idValue, true, new Dictionary<string, object> { ["commands"] = CommandNames }, null);

            var req = new BridgeRequest { Args = args };
            _queue.Enqueue(req);
            if (!req.Done.Wait(CommandTimeoutMs))
                return Fail(idValue, "timeout waiting for the main thread (app paused or no camera frame?)");
            return Compose(idValue, req.Error == null, req.Fields, req.Error);
        }

        private static string Fail(object id, string error) => Compose(id, false, null, error);

        private static string Compose(object id, bool ok, Dictionary<string, object> fields, string error)
        {
            var sb = new StringBuilder("{");
            sb.Append("\"id\":").Append(ExperimentJson.Write(id));
            sb.Append(",\"ok\":").Append(ok ? "true" : "false");
            if (!ok) sb.Append(",\"error\":").Append(ExperimentJson.Quote(error ?? "failed"));
            if (fields != null)
                foreach (var kv in fields)
                    sb.Append(',').Append(ExperimentJson.Quote(kv.Key)).Append(':').Append(ExperimentJson.Write(kv.Value));
            return sb.Append('}').ToString();
        }

        // ── Main thread ─────────────────────────────────────────────

        private void Update()
        {
            Volatile.Write(ref _appFrame, Time.frameCount);
            float dt = Time.unscaledDeltaTime;
            if (dt > 0) _fpsSmoothed = Mathf.Lerp((float)_fpsSmoothed, 1f / dt, 0.05f);

            double now = Time.realtimeSinceStartupAsDouble;
            if (now >= _nextSync)
            {
                _nextSync = now + 1.0;
                HeadsetSessionLog.Record("experiment_sync.csv", "dev_utc_ns,dev_realtime_s",
                    ExperimentClock.UtcNs, ExperimentClock.RealtimeNow());
            }
            if (now >= _nextWatchdog)
            {
                _nextWatchdog = now + 2.0;
                EnsureListener();
                if (_detector == null)
                {
                    _detector = FindFirstObjectByType<ForearmKeypointDetector>();
                    if (_detector != null)
                    {
                        _detector.OnForearmDetected += OnDetection;
                        // The headset films a screen: the physical base pose says nothing about
                        // the arm on it. Override with --set ForearmKeypointDetector.<flag>=false.
                        _detector.ExperimentIgnoreViewInput = true;
                        _detector.ExperimentDisableArcCrop = true;
                    }
                }
            }

            int budget = 16;
            while (budget-- > 0 && _queue.TryDequeue(out BridgeRequest req))
            {
                try { Execute(req); }
                catch (Exception e)
                {
                    UnityEngine.Debug.LogException(e);
                    req.Fail(e.GetType().Name + ": " + e.Message);
                }
            }
        }

        private void OnDetection(ForearmDetection d)
        {
            _detections++;
            _last = new LastDetection
            {
                Realtime = Time.realtimeSinceStartupAsDouble, Angle = d.ModelAngleDeg, AngleAvailable = d.ModelAngleAvailable,
                AngleConf = d.ModelAngleConfidence, TipConf = d.TipConfidence, MidConf = d.MidConfidence,
                HingeConf = d.HingeConfidence,
            };
            _hasLast = true;
        }

        public string HudText()
        {
            string sid = HeadsetSessionLog.SessionId ?? "-";
            if (sid.Length > 8) sid = sid.Substring(sid.Length - 8);
            return $"EXPERIMENT  bridge {(Connected ? "CONNECTED" : "waiting")}\n" +
                   $"cmd: {LastCommand}\ncond: {TrackingSessionConditions.ActiveLabel}  det: {_detections}  fps {_fpsSmoothed:F0}\n" +
                   $"session ..{sid}  luma {(_luma != null && _luma.Enabled ? "on" : "off")}";
        }

        private static Dictionary<string, object> Ok(string key, object value) =>
            new Dictionary<string, object> { [key] = value };

        private void Execute(BridgeRequest req)
        {
            string cmd = ExperimentJson.Str(req.Args, "cmd", "");
            _commandCount++;
            LastCommand = cmd;
            if (cmd != "status")
                HeadsetSessionLog.RecordEvent("experiment_cmd", ExperimentJson.Write(req.Args));

            switch (cmd)
            {
                case "status": req.Ok(Status()); break;
                case "mark":
                {
                    string label = ExperimentJson.Str(req.Args, "label", "");
                    HeadsetSessionLog.RecordEvent("experiment_mark", label);
                    req.Ok(new Dictionary<string, object>
                    {
                        ["dev_utc_ns"] = ExperimentClock.UtcNs, ["dev_realtime_s"] = ExperimentClock.RealtimeNow(),
                    });
                    break;
                }
                case "set_condition":
                {
                    var tsc = FindFirstObjectByType<TrackingSessionConditions>();
                    if (tsc == null) { req.Fail("no TrackingSessionConditions in the scene"); break; }
                    int index = -1;
                    if (req.Args.TryGetValue("index", out object iv) && iv is double di) index = (int)di;
                    else
                    {
                        string label = ExperimentJson.Str(req.Args, "label", null);
                        for (int i = 0; label != null && i < TrackingSessionConditions.Conditions.Length; i++)
                            if (string.Equals(TrackingSessionConditions.Conditions[i].Label, label, StringComparison.OrdinalIgnoreCase)) index = i;
                    }
                    if (index < 0 || index >= TrackingSessionConditions.Conditions.Length)
                    { req.Fail("give a valid index 0.." + (TrackingSessionConditions.Conditions.Length - 1) + " or label"); break; }
                    tsc.Apply(index);
                    req.Ok(Ok("condition", TrackingSessionConditions.ActiveLabel));
                    break;
                }
                case "set_tracked_crop":
                {
                    var tsc = FindFirstObjectByType<TrackingSessionConditions>();
                    if (tsc == null) { req.Fail("no TrackingSessionConditions in the scene"); break; }
                    tsc.SetTrackedCrop(ExperimentJson.Bool(req.Args, "on", false));
                    req.Ok(Ok("condition", TrackingSessionConditions.ActiveLabel));
                    break;
                }
                case "get": GetSet(req, false); break;
                case "set": GetSet(req, true); break;
                case "luma":
                {
                    if (_luma == null) { req.Fail("no luminance probe"); break; }
                    _luma.Enabled = ExperimentJson.Bool(req.Args, "on", true);
                    req.Ok(LumaFields());
                    break;
                }
                case "vision":
                {
                    var fusion = FindFirstObjectByType<KalmanPoseFusion>();
                    if (fusion == null) { req.Fail("no KalmanPoseFusion in the scene"); break; }
                    if (req.Args.ContainsKey("on")) fusion.SetVisionTracking(ExperimentJson.Bool(req.Args, "on", true));
                    req.Ok(Ok("vision", VisionOn(fusion)));
                    break;
                }
                case "snapshot":
                    if (_snaps == null) { req.Fail("no snapshot component"); break; }
                    _snaps.RequestSnapshot(req, (int)ExperimentJson.Num(req.Args, "max_width", 640));
                    break;
                case "dump":
                    if (_snaps == null) { req.Fail("no snapshot component"); break; }
                    _snaps.SetDump((int)ExperimentJson.Num(req.Args, "every_n", 0), (int)ExperimentJson.Num(req.Args, "max_width", 640));
                    req.Ok(Ok("dump_every_n", _snaps.DumpEveryN));
                    break;
                case "flush":
                    HeadsetSessionLog.Flush();
                    req.Ok();
                    break;
                case "quit":
                    req.Ok();
                    HeadsetSessionLog.RecordEvent("experiment_quit", "bridge");
                    HeadsetSessionLog.Flush();
                    StartCoroutine(QuitSoon());
                    break;
                default:
                    req.Fail("unknown cmd '" + cmd + "'");
                    break;
            }
        }

        private System.Collections.IEnumerator QuitSoon()
        {
            yield return new WaitForSecondsRealtime(0.4f);
            Application.Quit();
        }

        private static bool VisionOn(KalmanPoseFusion f)
        {
            if (f == null) return false;
            var fi = typeof(KalmanPoseFusion).GetField("_visionTrackingEnabled",
                System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic);
            return fi != null && (bool)fi.GetValue(f);
        }

        private Dictionary<string, object> LumaFields() => new Dictionary<string, object>
        {
            ["luma"] = _luma != null && _luma.Enabled,
            ["luma_mean"] = _luma != null ? _luma.LastMean : float.NaN,
            ["luma_center"] = _luma != null ? _luma.LastCenter : float.NaN,
        };

        private Dictionary<string, object> Status()
        {
            var cam = FindFirstObjectByType<CameraFrameProvider>();
            var f = LumaFields();
            var s = new Dictionary<string, object>
            {
                ["session_id"] = HeadsetSessionLog.SessionId,
                ["session_dir"] = HeadsetSessionLog.SessionDir,
                ["scene"] = SceneManager.GetActiveScene().name,
                ["app_id"] = Application.identifier,
                ["build_guid"] = Application.buildGUID,
                ["condition"] = TrackingSessionConditions.ActiveLabel,
                ["tracked_crop"] = TrackingSessionConditions.TrackedCropOn,
                ["backend"] = _detector != null ? _detector.ActiveEngineName : null,
                ["camera_streaming"] = cam != null && cam.IsStreaming,
                ["fps"] = _fpsSmoothed,
                ["detections"] = _detections,
                ["luma"] = f["luma"], ["luma_mean"] = f["luma_mean"], ["luma_center"] = f["luma_center"],
                ["dump_every_n"] = _snaps != null ? _snaps.DumpEveryN : 0,
                ["commands_handled"] = _commandCount,
                ["vision"] = VisionOn(FindFirstObjectByType<KalmanPoseFusion>()),
            };
            if (_hasLast)
                s["last_detection"] = new Dictionary<string, object>
                {
                    ["realtime_s"] = _last.Realtime, ["angle_deg"] = _last.AngleAvailable ? (object)_last.Angle : null,
                    ["angle_conf"] = _last.AngleConf, ["tip_conf"] = _last.TipConf, ["mid_conf"] = _last.MidConf,
                    ["hinge_conf"] = _last.HingeConf,
                };
            else s["last_detection"] = null;
            return s;
        }

        // ── Reflection get / set ────────────────────────────────────

        private static readonly Dictionary<string, Type> TypeCache = new Dictionary<string, Type>();

        private static Type FindType(string name)
        {
            if (TypeCache.TryGetValue(name, out Type cached)) return cached;
            Type found = null;
            foreach (Assembly asm in AppDomain.CurrentDomain.GetAssemblies())
            {
                Type[] types;
                try { types = asm.GetTypes(); }
                catch (ReflectionTypeLoadException e) { types = e.Types; }
                catch { continue; }
                foreach (Type t in types)
                {
                    if (t == null || !typeof(UnityEngine.Object).IsAssignableFrom(t)) continue;
                    if (t.Name == name || t.FullName == name) { found = t; break; }
                }
                if (found != null) break;
            }
            TypeCache[name] = found;
            return found;
        }

        private void GetSet(BridgeRequest req, bool set)
        {
            string target = ExperimentJson.Str(req.Args, "target", "");
            int dot = target.LastIndexOf('.');
            if (dot <= 0 || dot == target.Length - 1) { req.Fail("target must be TypeName.member"); return; }
            string typeName = target.Substring(0, dot), member = target.Substring(dot + 1);
            Type type = FindType(typeName);
            if (type == null) { req.Fail("unknown component type '" + typeName + "'"); return; }

            FieldInfo field = null;
            PropertyInfo prop = null;
            for (Type t = type; t != null && field == null && prop == null; t = t.BaseType)
            {
                const BindingFlags declared = BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.DeclaredOnly;
                FieldInfo fi = t.GetField(member, declared);
                if (fi != null && (fi.IsPublic || fi.GetCustomAttribute<SerializeField>() != null)) { field = fi; break; }
                PropertyInfo pi = t.GetProperty(member, declared);
                if (pi != null && pi.GetGetMethod(false) != null && (!set || pi.GetSetMethod(false) != null)) prop = pi;
            }
            if (field == null && prop == null) { req.Fail("no public/[SerializeField] member '" + member + "' on " + type.Name); return; }
            Type vt = field != null ? field.FieldType : prop.PropertyType;
            if (!(vt == typeof(bool) || vt == typeof(int) || vt == typeof(float) || vt == typeof(double) ||
                  vt == typeof(string) || vt == typeof(long) || vt.IsEnum))
            { req.Fail("unsupported member type " + vt.Name); return; }

            UnityEngine.Object[] instances = FindObjectsByType(type, FindObjectsSortMode.None);
            if (instances.Length == 0) { req.Fail("no active instance of " + type.Name); return; }

            object newValue = null;
            if (set)
            {
                if (!req.Args.TryGetValue("value", out object raw)) { req.Fail("missing value"); return; }
                try { newValue = ConvertValue(raw, vt); }
                catch (Exception e) { req.Fail("bad value: " + e.Message); return; }
                foreach (UnityEngine.Object o in instances)
                {
                    if (field != null) field.SetValue(o, newValue);
                    else prop.SetValue(o, newValue);
                }
            }
            object current = field != null ? field.GetValue(instances[0]) : prop.GetValue(instances[0]);
            req.Ok(new Dictionary<string, object> { ["value"] = current, ["count"] = instances.Length });
        }

        private static object ConvertValue(object raw, Type vt)
        {
            if (vt == typeof(bool))
                return raw is bool b ? b : raw is double d ? d != 0 : bool.Parse(Convert.ToString(raw));
            if (vt == typeof(string)) return raw is string s ? s : ExperimentJson.Write(raw);
            if (vt.IsEnum)
                return raw is double e ? Enum.ToObject(vt, (long)e) : Enum.Parse(vt, Convert.ToString(raw), true);
            double num = raw is double dd ? dd : double.Parse(Convert.ToString(raw), System.Globalization.CultureInfo.InvariantCulture);
            if (vt == typeof(int)) return (int)Math.Round(num);
            if (vt == typeof(long)) return (long)Math.Round(num);
            if (vt == typeof(float)) return (float)num;
            return num;
        }
    }
}
