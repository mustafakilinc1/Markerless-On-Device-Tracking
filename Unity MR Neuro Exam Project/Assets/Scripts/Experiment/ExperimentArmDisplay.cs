using System;
using System.Collections;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Threading;
using UnityEngine;

namespace Experiment
{
    /// <summary>
    /// PC-side sim arm display (SPEC sections 2, 5, 6). Runs in Editor Play mode inside the generated
    /// "Experiment Arm Display" scene: renders the 3DGS robot arm at programmed hinge angles/views into a
    /// 1280x960 RenderTexture (the generator's Quest 4:3 capture projection), draws it fullscreen with the
    /// exact layout of rig/layout.py (letterboxed image, ArUco tiles, label text, 16-bit code strip), and
    /// writes display_log.csv with the same columns/semantics as Tools/ExperimentRig/frame_player.py.
    ///
    /// Control: newline-delimited JSON over TCP 127.0.0.1:47812 (see HandleLine).
    ///
    /// pc_utc_ns timing: taken with ExperimentClock.UtcNs inside WaitForEndOfFrame of the frame whose
    /// OnGUI drew the new content, i.e. after Unity has issued all draw calls for that frame but BEFORE the
    /// swap-chain Present. The true photon time is later by the render-thread/vsync latency (about 1 to 2
    /// frames in the Editor); this bias is constant and is absorbed by the sync-burst display_to_capture fit.
    /// </summary>
    [DefaultExecutionOrder(-50)]
    public sealed class ExperimentArmDisplay : MonoBehaviour
    {
        public SyntheticKeypointDataGenerator generator;
        public int port = 47812;
        [Range(0, 255)] public int backgroundGray = 128;
        [Tooltip("Optional folder of .png/.jpg backgrounds; one is picked per item (seeded by item id). Empty = solid gray.")]
        public string backgroundFolder = "";
        [Tooltip("Draw GT keypoint markers (tip red, mid green, hinge blue) on the screen. Debug only; OFF for experiments.")]
        public bool debugMarkers = false;

        public static ExperimentArmDisplay Instance { get; private set; }

        // ── state shared with the socket threads ─────────────────────
        private readonly object _stLock = new object();
        private string _state = "idle", _itemId = "", _error = "";
        private int _seq;
        private volatile bool _stop;
        private double _fps;

        private sealed class Cmd { public Dictionary<string, object> Req; public string Reply; public ManualResetEventSlim Done = new ManualResetEventSlim(false); }
        private readonly ConcurrentQueue<Cmd> _cmds = new ConcurrentQueue<Cmd>();
        private TcpListener _listener;
        private Thread _acceptThread;
        private volatile bool _closing;

        // ── rendering state (main thread) ────────────────────────────
        private ExperimentSimArmRig _rig;
        private Camera _screenCam;
        private sealed class Content
        {
            public int Kind;                       // 0 black, 1 white, 2 arm
            public ExperimentDisplayLayout Lay;
            public int Seq;
            public string Text;
            public int[] Bits = new int[ExperimentDisplayLayout.CodeCells];
            public readonly float[] Kx = new float[3], Ky = new float[3];
            public readonly bool[] Kv = new bool[3];
            public Texture Bg;
        }
        private Content _content = new Content { Kind = 0 };
        private Content _preview;                  // static preview (show command), re-applied each frame
        private object _previewItem; private ExperimentSimArmRig.View _previewView; private float _previewHinge;
        private readonly ExperimentSimArmRig.Kp[] _kps = new ExperimentSimArmRig.Kp[3];

        // ── log ──────────────────────────────────────────────────────
        private struct Row
        {
            public int Seq; public string ItemId, Source, Event; public long PcUtcNs; public int HoldMs;
            public string GtAngle; public string[] Gt; public bool HasImg; public RectInt Img;
            public int ScreenW, ScreenH; public string SrcPath; public int Level;
        }
        private Row _pending; private bool _hasPending;
        private StreamWriter _log;
        private double _lastFlush;
        private long _plan;                        // planned present time (UtcNs) of the NEXT change
        private double _frameNs = 16_666_667;
        private int _seqCounter;
        private Coroutine _play;
        private string _bgFolderResolved; private List<string> _bgFiles; private Texture2D _bgTex; private string _bgTexPath;
        private bool _bgTransparent;

        private const string Header = "seq,item_id,source,event,pc_utc_ns,hold_ms,gt_angle_deg,gt_tip_x,gt_tip_y,gt_mid_x,gt_mid_y,gt_hinge_x,gt_hinge_y,img_x,img_y,img_w,img_h,screen_w,screen_h,src_path,level";

        // ── lifecycle ────────────────────────────────────────────────
        private void Awake()
        {
            Instance = this;
            Application.runInBackground = true;
            QualitySettings.vSyncCount = 1;
            double hz = Screen.currentResolution.refreshRateRatio.value;
            Application.targetFrameRate = hz > 20 ? Mathf.RoundToInt((float)hz) : 60;
            Cursor.visible = false;
        }

        private void Start()
        {
            try
            {
                if (generator == null) generator = FindFirstObjectByType<SyntheticKeypointDataGenerator>(FindObjectsInactive.Include);
                _rig = new ExperimentSimArmRig(generator);
                ApplyBackground();
                var go = new GameObject("ExperimentScreenCamera");
                go.transform.SetParent(transform, false);
                _screenCam = go.AddComponent<Camera>();
                _screenCam.clearFlags = CameraClearFlags.SolidColor;
                _screenCam.backgroundColor = Color.black;
                _screenCam.cullingMask = 0;
                _screenCam.depth = -100;
                _screenCam.allowHDR = false; _screenCam.allowMSAA = false;
                // NOTE: do not pose the arm here. TelemetrySplatAvatarController captures the forearm's authored
                // rotation in its own Start; posing before that bakes the pose into its zero (measured: -60 deg shift).
            }
            catch (Exception e)
            {
                SetState("error", e.Message);
                Debug.LogError("[ExperimentArmDisplay] init failed: " + e);
            }
            StartServer();
            StartCoroutine(EndOfFrameLoop());
        }

        private void OnDestroy()
        {
            if (Instance == this) Instance = null;
            _closing = true;
            try { if (_listener != null) _listener.Stop(); } catch { }
            CloseLog();
            if (_rig != null) _rig.Dispose();
        }

        private void OnApplicationFocus(bool focus) { Application.runInBackground = true; }

        private void Update()
        {
            double dt = Time.unscaledDeltaTime;
            if (dt > 0) { _frameNs = _frameNs * 0.95 + dt * 1e9 * 0.05; _fps = 1.0 / Math.Max(dt, 1e-6); }
            while (Time.frameCount > 5 && _cmds.TryDequeue(out Cmd c)) RunCmd(c);   // let every Start() run first
            if (_preview != null && _state != "playing") RefreshPreview();
            if (_log != null && Time.realtimeSinceStartupAsDouble - _lastFlush > 1.0)
            {
                _lastFlush = Time.realtimeSinceStartupAsDouble;
                try { _log.Flush(); } catch { }
            }
        }

        // ── TCP server ───────────────────────────────────────────────
        private void StartServer()
        {
            try
            {
                _listener = new TcpListener(IPAddress.Loopback, port);
                _listener.Server.SetSocketOption(SocketOptionLevel.Socket, SocketOptionName.ReuseAddress, true);
                _listener.Start(8);
            }
            catch (Exception e)
            {
                Debug.LogError("[ExperimentArmDisplay] cannot listen on " + port + ": " + e.Message);
                return;
            }
            _acceptThread = new Thread(AcceptLoop) { IsBackground = true, Name = "ExperimentArmDisplay accept" };
            _acceptThread.Start();
            Debug.Log("[ExperimentArmDisplay] Listening on 127.0.0.1:" + port);
        }

        private void AcceptLoop()
        {
            while (!_closing)
            {
                TcpClient cl;
                try { cl = _listener.AcceptTcpClient(); }
                catch { break; }
                var t = new Thread(() => Serve(cl)) { IsBackground = true, Name = "ExperimentArmDisplay client" };
                t.Start();
            }
        }

        private void Serve(TcpClient cl)
        {
            try
            {
                using (cl)
                using (var ns = cl.GetStream())
                {
                    var sb = new StringBuilder();
                    var buf = new byte[4096];
                    while (!_closing)
                    {
                        int n = ns.Read(buf, 0, buf.Length);
                        if (n <= 0) break;
                        sb.Append(Encoding.UTF8.GetString(buf, 0, n));
                        int nl;
                        string all = sb.ToString();
                        int start = 0;
                        while ((nl = all.IndexOf('\n', start)) >= 0)
                        {
                            string line = all.Substring(start, nl - start).Trim();
                            start = nl + 1;
                            if (line.Length == 0) continue;
                            byte[] reply = Encoding.UTF8.GetBytes(HandleLine(line) + "\n");
                            ns.Write(reply, 0, reply.Length);
                        }
                        sb.Clear();
                        sb.Append(all.Substring(start));
                    }
                }
            }
            catch { }
        }

        /// <summary>Request {"id":..,"cmd":..,...}. ping/status/commands are answered on the socket thread;
        /// play/stop/show/set run on the main thread.  Replies echo "id" and always carry "ok".</summary>
        private string HandleLine(string line)
        {
            Dictionary<string, object> req;
            try { req = ExperimentJson.Parse(line) as Dictionary<string, object>; }
            catch (Exception e) { return Err(null, "bad json: " + e.Message); }
            if (req == null) return Err(null, "request must be a json object");
            string cmd = ExperimentJson.Str(req, "cmd", "");
            object id = req.ContainsKey("id") ? req["id"] : null;
            try
            {
                switch (cmd)
                {
                    case "ping":
                        return Ok(id, new Dictionary<string, object> { { "pc_utc_ns", ExperimentClock.UtcNs } });
                    case "status":
                        return Ok(id, StatusFields());
                    case "commands":
                        return Ok(id, new Dictionary<string, object> { { "commands", new List<object> { "ping", "status", "play", "stop", "show", "set", "commands" } } });
                    case "play": case "stop": case "show": case "set":
                    {
                        var c = new Cmd { Req = req };
                        _cmds.Enqueue(c);
                        if (!c.Done.Wait(8000)) return Err(id, "main thread did not respond (Editor paused?)");
                        return c.Reply;
                    }
                    default:
                        return Err(id, "unknown cmd '" + cmd + "'");
                }
            }
            catch (Exception e) { return Err(id, e.Message); }
        }

        private Dictionary<string, object> StatusFields()
        {
            lock (_stLock)
                return new Dictionary<string, object>
                {
                    { "state", _state }, { "seq", _seq }, { "item_id", _itemId }, { "error", _error },
                    { "fps", Math.Round(_fps, 1) }, { "port", port },
                };
        }

        private static string Ok(object id, Dictionary<string, object> f)
        {
            var d = new Dictionary<string, object>();
            if (id != null) d["id"] = id;
            d["ok"] = true;
            foreach (var kv in f) d[kv.Key] = kv.Value;
            return ExperimentJson.Write(d);
        }

        private static string Err(object id, string msg)
        {
            var d = new Dictionary<string, object>();
            if (id != null) d["id"] = id;
            d["ok"] = false; d["error"] = msg;
            return ExperimentJson.Write(d);
        }

        private void SetState(string state, string error = null, int? seq = null, string item = null)
        {
            lock (_stLock)
            {
                _state = state;
                if (error != null) _error = error;
                if (seq.HasValue) _seq = seq.Value;
                if (item != null) _itemId = item;
            }
        }

        // ── main-thread commands ─────────────────────────────────────
        private void RunCmd(Cmd c)
        {
            object id = c.Req.ContainsKey("id") ? c.Req["id"] : null;
            try
            {
                string cmd = ExperimentJson.Str(c.Req, "cmd", "");
                switch (cmd)
                {
                    case "play": c.Reply = CmdPlay(id, c.Req); break;
                    case "stop":
                        _stop = true;
                        c.Reply = Ok(id, StatusFields());
                        break;
                    case "show": c.Reply = CmdShow(id, c.Req); break;
                    case "set":
                        if (c.Req.ContainsKey("debug_markers")) debugMarkers = ExperimentJson.Bool(c.Req, "debug_markers", debugMarkers);
                        if (c.Req.ContainsKey("background_gray")) { backgroundGray = (int)ExperimentJson.Num(c.Req, "background_gray", backgroundGray); ApplyBackground(); }
                        if (c.Req.ContainsKey("clear")) { _preview = null; _content = new Content { Kind = 0 }; }
                        c.Reply = Ok(id, StatusFields());
                        break;
                    default: c.Reply = Err(id, "unknown cmd"); break;
                }
            }
            catch (Exception e) { c.Reply = Err(id, e.Message); }
            c.Done.Set();
        }

        private string CmdPlay(object id, Dictionary<string, object> req)
        {
            if (_rig == null) return Err(id, "display not initialised: " + _error);
            if (_state == "playing") return Err(id, "busy: already playing");
            string path = ExperimentJson.Str(req, "playlist", null);
            string logPath = ExperimentJson.Str(req, "display_log", null);
            if (string.IsNullOrEmpty(path) || !File.Exists(path)) return Err(id, "playlist not found: " + path);
            if (req.ContainsKey("debug_markers")) debugMarkers = ExperimentJson.Bool(req, "debug_markers", debugMarkers);
            var pl = ExperimentJson.Parse(File.ReadAllText(path)) as Dictionary<string, object>;
            if (pl == null) return Err(id, "playlist is not a json object");
            var items = new List<Dictionary<string, object>>();
            var raw = pl.ContainsKey("items") ? pl["items"] as List<object> : null;
            if (raw == null) return Err(id, "playlist has no items");
            foreach (object o in raw)
            {
                var d = o as Dictionary<string, object>;
                string src = d == null ? null : ExperimentJson.Str(d, "source", "");
                if (src == "sim" || src == "sim_sweep") items.Add(d);
            }
            if (items.Count == 0) return Err(id, "playlist has no sim/sim_sweep items");
            _preview = null;
            _stop = false;
            OpenLog(logPath);
            SetState("playing", "", 0, "start");
            _seqCounter = 0;
            _play = StartCoroutine(Guard(PlayInner(pl, items)));
            return Ok(id, new Dictionary<string, object> { { "state", "playing" }, { "items", items.Count } });
        }

        private string CmdShow(object id, Dictionary<string, object> req)
        {
            if (_rig == null) return Err(id, "display not initialised");
            if (_state == "playing") return Err(id, "busy: playing");
            _previewItem = req.ContainsKey("view") ? req["view"] : null;
            _previewView = _rig.Resolve(_previewItem, "show", 7);
            _previewHinge = (float)ExperimentJson.Num(req, "hinge_deg", -60);
            if (req.ContainsKey("debug_markers")) debugMarkers = ExperimentJson.Bool(req, "debug_markers", debugMarkers);
            _preview = new Content();
            RefreshPreview();
            return Ok(id, new Dictionary<string, object> { { "state", _state }, { "view", _previewView.Desc } });
        }

        private void RefreshPreview()
        {
            double? gt;
            _content = BuildArm(0, "preview", "preview", _previewHinge, _previewView, out gt, null);
        }

        // ── playback ─────────────────────────────────────────────────
        private IEnumerator Guard(IEnumerator inner)
        {
            string err = null;
            while (true)
            {
                bool more;
                try { more = inner.MoveNext(); }
                catch (Exception e) { err = e.Message; Debug.LogError("[ExperimentArmDisplay] playback failed: " + e); break; }
                if (!more) break;
                yield return inner.Current;
            }
            _hasPending = false;
            CloseLog();
            _content = new Content { Kind = 0 };
            _play = null;
            if (err != null) SetState("error", err);
            else SetState("done", "");
        }

        private IEnumerator Hold()
        {
            do { yield return null; }
            while (!_stop && ExperimentClock.UtcNs < _plan - (long)(_frameNs * 0.5));
        }

        private int ArgI(Dictionary<string, object> d, string k, int def) { return (int)ExperimentJson.Num(d, k, def); }

        private IEnumerator PlayInner(Dictionary<string, object> pl, List<Dictionary<string, object>> items)
        {
            var sync = pl.ContainsKey("sync") ? pl["sync"] as Dictionary<string, object> : null;
            if (sync == null) sync = new Dictionary<string, object>();
            bool syncStart = ExperimentJson.Bool(sync, "start", true), syncEnd = ExperimentJson.Bool(sync, "end", true);
            int seed = ArgI(sync, "seed", 7), segs = ArgI(sync, "segments", 24);
            int minMs = ArgI(sync, "min_ms", 120), maxMs = ArgI(sync, "max_ms", 400);
            string style = ExperimentJson.Str(sync, "style", "flash");
            int dflt = ArgI(pl, "default_hold_ms", 500);
            ConfigureBackground(pl);
            ExperimentSimArmRig.View firstView = _rig.Resolve(items[0].ContainsKey("view") ? items[0]["view"] : null, ExperimentJson.Str(items[0], "id", "item"), seed);
            float firstHinge = (float)ExperimentJson.Num(items[0], items[0].ContainsKey("hinge_deg") ? "hinge_deg" : "from_deg", -60);
            _plan = 0;

            Present(new Content { Kind = 0 }, "start", "sync", "start", 600, 0);
            yield return Hold();
            if (syncStart)
            {
                foreach (var b in BurstContent(style, firstHinge, firstView, "sync_start", seed, segs, minMs, maxMs, false)) { if (_stop) break; yield return b; }
            }
            Present(new Content { Kind = 0 }, "sync_start", "sync", "blink", 500, 0);
            yield return Hold();

            int seq = 0;
            foreach (var item in items)
            {
                if (_stop) break;
                string iid = ExperimentJson.Str(item, "id", "item");
                string src = ExperimentJson.Str(item, "source", "sim");
                var view = _rig.Resolve(item.ContainsKey("view") ? item["view"] : null, iid, seed);
                PickBackground(iid);
                if (src == "sim")
                {
                    float hinge = (float)ExperimentJson.Num(item, "hinge_deg", -60);
                    int hold = ArgI(item, "hold_ms", dflt);
                    seq++; _seqCounter = seq;
                    PresentArm(seq, iid, "sim", "show", hold, hinge, view);
                    yield return Hold();
                }
                else
                {
                    double from = ExperimentJson.Num(item, "from_deg", -10), to = ExperimentJson.Num(item, "to_deg", -130);
                    double rate = Math.Max(1e-3, ExperimentJson.Num(item, "deg_per_s", 30));
                    double dur = Math.Abs(to - from) / rate;
                    double sign = to >= from ? 1 : -1;
                    long t0 = ExperimentClock.UtcNs;
                    while (!_stop)
                    {
                        double t = (ExperimentClock.UtcNs - t0) / 1e9;
                        bool last = t >= dur;
                        double ang = last ? to : from + sign * rate * t;
                        seq++; _seqCounter = seq;
                        PresentArm(seq, iid, "sim_sweep", "show", (int)Math.Round(_frameNs / 1e6), (float)ang, view);
                        yield return null;
                        if (last) break;
                    }
                }
            }
            if (!_stop && syncEnd)
            {
                foreach (var b in BurstContent(style, firstHinge, firstView, "sync_end", seed, segs, minMs, maxMs, true)) { if (_stop) break; yield return b; }
            }
            Present(new Content { Kind = 0 }, "end", "sync", "end", 500, 0, _stop ? "aborted" : "");
            if (!_stop) yield return Hold(); else yield return null;
        }

        /// <summary>Yields (via nested IEnumerators) the burst segments; arm style alternates the fixed first sim pose with black.</summary>
        private IEnumerable BurstContent(string style, float hinge, ExperimentSimArmRig.View view, string itemId, int seed, int segs, int minMs, int maxMs, bool end)
        {
            var seqn = PyRandom.SyncSequence(seed, segs, minMs, maxMs, end);
            foreach (var seg in seqn)
            {
                if (_stop) yield break;
                int level = seg.Key;
                if (style == "arm" && level == 1)
                {
                    double? gt;
                    var c = BuildArm(_seqCounter, itemId, "sync", hinge, view, out gt, null);
                    Present(c, itemId, "sync", "blink", seg.Value, 1, "", true);
                }
                else
                    Present(new Content { Kind = level == 1 ? 1 : 0 }, itemId, "sync", "blink", seg.Value, level);
                yield return Hold();
            }
        }

        // ── presenting ───────────────────────────────────────────────
        private void Present(Content c, string itemId, string source, string evt, int holdMs, int level, string srcPath = "", bool hasImg = false)
        {
            long now = ExperimentClock.UtcNs;
            if (_plan == 0 || now > _plan + 250_000_000L) _plan = now;
            _plan += holdMs * 1_000_000L;
            _content = c;
            _pending = new Row
            {
                Seq = c.Kind == 2 && !hasImg ? c.Seq : 0, ItemId = itemId, Source = source, Event = evt, HoldMs = holdMs,
                ScreenW = Screen.width, ScreenH = Screen.height, SrcPath = srcPath, Level = level,
                HasImg = hasImg, Img = hasImg ? c.Lay.Img : default(RectInt),
            };
            if (evt != "show") _pending.Seq = (evt == "end" || itemId == "sync_end") ? _seqCounter : 0;
            _hasPending = true;
            SetState("playing", null, _pending.Seq, itemId);
        }

        private void PresentArm(int seq, string itemId, string source, string evt, int holdMs, float hinge, ExperimentSimArmRig.View view)
        {
            double? gt;
            string[] gtPx;
            var c = BuildArm(seq, itemId, source, hinge, view, out gt, null);
            long now = ExperimentClock.UtcNs;
            if (_plan == 0 || now > _plan + 250_000_000L) _plan = now;
            _plan += holdMs * 1_000_000L;
            gtPx = new string[6];
            for (int i = 0; i < 3; i++)
                if (c.Kv[i])
                {
                    gtPx[2 * i] = c.Kx[i].ToString("F2", CultureInfo.InvariantCulture);
                    gtPx[2 * i + 1] = c.Ky[i].ToString("F2", CultureInfo.InvariantCulture);
                }
            _content = c;
            _pending = new Row
            {
                Seq = seq, ItemId = itemId, Source = source, Event = evt, HoldMs = holdMs,
                GtAngle = hinge.ToString("F4", CultureInfo.InvariantCulture), Gt = gtPx,
                HasImg = true, Img = c.Lay.Img, ScreenW = Screen.width, ScreenH = Screen.height,
                SrcPath = view.Desc, Level = -1,
            };
            _hasPending = true;
            SetState("playing", null, seq, itemId);
        }

        /// <summary>Poses the arm for this frame, projects GT, and builds the screen content.</summary>
        private Content BuildArm(int seq, string itemId, string source, float hinge, ExperimentSimArmRig.View view, out double? gtAngle, object unused)
        {
            Pose pose = _rig.Apply(hinge, view);
            _rig.Project(pose, _kps);
            int rw = _rig.Rt.width, rh = _rig.Rt.height;
            var lay = ExperimentDisplayLayout.Compute(Screen.width, Screen.height, rw, rh);
            var c = new Content { Kind = 2, Lay = lay, Seq = seq, Bg = _bgTransparent ? _bgTex : null };
            for (int i = 0; i < 3; i++)
            {
                c.Kv[i] = _kps[i].Valid;
                c.Kx[i] = lay.Img.x + _kps[i].X * lay.Img.width / rw;
                c.Ky[i] = lay.Img.y + _kps[i].Y * lay.Img.height / rh;
            }
            long t = ExperimentClock.UtcNs;
            string shown = ExperimentClock.UtcNsToIso(t).Substring(11, 12);
            gtAngle = hinge;
            c.Text = ExperimentDisplayLayout.LabelText(seq, itemId, hinge, source, shown);
            ExperimentDisplayLayout.CodeBitsOf(seq, c.Bits);
            return c;
        }

        // ── end-of-frame stamping and log ────────────────────────────
        private IEnumerator EndOfFrameLoop()
        {
            var w = new WaitForEndOfFrame();
            while (true)
            {
                yield return w;
                if (_hasPending)
                {
                    _hasPending = false;
                    _pending.PcUtcNs = ExperimentClock.UtcNs;
                    WriteRow(_pending);
                }
            }
        }

        private void OpenLog(string path)
        {
            CloseLog();
            if (string.IsNullOrEmpty(path)) return;
            string dir = Path.GetDirectoryName(Path.GetFullPath(path));
            if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);
            _log = new StreamWriter(new FileStream(path, FileMode.Create, FileAccess.Write, FileShare.Read), new UTF8Encoding(false));
            _log.NewLine = "\n";
            _log.Write(Header + "\r\n");
        }

        private void CloseLog()
        {
            if (_log == null) return;
            try { _log.Flush(); _log.Dispose(); } catch { }
            _log = null;
        }

        private static string Csv(string s)
        {
            if (s == null) return "";
            return s.IndexOfAny(new[] { ',', '"', '\n', '\r' }) >= 0 ? "\"" + s.Replace("\"", "\"\"") + "\"" : s;
        }

        private void WriteRow(Row r)
        {
            if (_log == null) return;
            var sb = new StringBuilder(220);
            sb.Append(r.Seq).Append(',').Append(Csv(r.ItemId)).Append(',').Append(r.Source).Append(',').Append(r.Event).Append(',')
              .Append(r.PcUtcNs).Append(',').Append(r.HoldMs).Append(',').Append(r.GtAngle ?? "");
            for (int i = 0; i < 6; i++) sb.Append(',').Append(r.Gt != null ? (r.Gt[i] ?? "") : "");
            if (r.HasImg) sb.Append(',').Append(r.Img.x).Append(',').Append(r.Img.y).Append(',').Append(r.Img.width).Append(',').Append(r.Img.height);
            else sb.Append(",,,,");
            sb.Append(',').Append(r.ScreenW).Append(',').Append(r.ScreenH).Append(',').Append(Csv(r.SrcPath)).Append(',');
            if (r.Level >= 0) sb.Append(r.Level);
            sb.Append("\r\n");
            _log.Write(sb.ToString());
        }

        // ── background ───────────────────────────────────────────────
        private void ConfigureBackground(Dictionary<string, object> pl)
        {
            var bg = pl.ContainsKey("background") ? pl["background"] as Dictionary<string, object> : null;
            if (bg != null)
            {
                if (bg.ContainsKey("gray")) backgroundGray = (int)ExperimentJson.Num(bg, "gray", backgroundGray);
                if (bg.ContainsKey("folder")) backgroundFolder = ExperimentJson.Str(bg, "folder", "");
            }
            ApplyBackground();
        }

        private void ApplyBackground()
        {
            if (_rig == null) return;
            bool hasFolder = !string.IsNullOrEmpty(backgroundFolder) && Directory.Exists(backgroundFolder);
            _bgTransparent = hasFolder;
            float g = backgroundGray / 255f;
            _rig.SetBackground(new Color(g, g, g, 1f), hasFolder);
            if (hasFolder && _bgFolderResolved != backgroundFolder)
            {
                _bgFolderResolved = backgroundFolder;
                _bgFiles = new List<string>();
                foreach (string f in Directory.GetFiles(backgroundFolder))
                {
                    string e = Path.GetExtension(f).ToLowerInvariant();
                    if (e == ".png" || e == ".jpg" || e == ".jpeg") _bgFiles.Add(f);
                }
                _bgFiles.Sort(StringComparer.Ordinal);
            }
        }

        private void PickBackground(string itemId)
        {
            if (!_bgTransparent || _bgFiles == null || _bgFiles.Count == 0) { _bgTransparent = false; _rig.SetBackground(new Color(backgroundGray / 255f, backgroundGray / 255f, backgroundGray / 255f, 1f), false); return; }
            int h = 17;
            foreach (char ch in itemId) h = h * 31 + ch;
            string p = _bgFiles[(h & 0x7fffffff) % _bgFiles.Count];
            if (p == _bgTexPath) return;
            if (_bgTex == null) _bgTex = new Texture2D(2, 2, TextureFormat.RGB24, false);
            ImageConversion.LoadImage(_bgTex, File.ReadAllBytes(p));
            _bgTexPath = p;
        }

        // ── IMGUI drawing (matches frame_player.Composer.frame) ──────
        private GUIStyle _style; private Font _font;
        private Texture2D _white;
        private int _fitW = -1, _fitSize = 40;

        private void Fill(Rect r, Color c)
        {
            GUI.color = c;
            GUI.DrawTexture(r, _white);
        }

        private void OnGUI()
        {
            if (Event.current.type != EventType.Repaint) return;
            if (_white == null)
            {
                _white = Texture2D.whiteTexture;
                _font = Font.CreateDynamicFontFromOSFont(new[] { "Consolas", "Courier New", "Arial" }, 32);
                _style = new GUIStyle { font = _font, alignment = TextAnchor.UpperLeft, wordWrap = false, clipping = TextClipping.Overflow };
                _style.normal.textColor = Color.white;
            }
            var c = _content;
            int W = Screen.width, H = Screen.height;
            Fill(new Rect(0, 0, W, H), c.Kind == 1 ? Color.white : Color.black);
            if (c.Kind != 2 || c.Lay == null) { GUI.color = Color.white; return; }
            var lay = c.Lay;
            var ir = lay.Img;
            GUI.color = Color.white;
            if (c.Bg != null) GUI.DrawTexture(new Rect(ir.x, ir.y, ir.width, ir.height), c.Bg, ScaleMode.StretchToFill, false);
            GUI.DrawTexture(new Rect(ir.x, ir.y, ir.width, ir.height), _rig.Rt, ScaleMode.StretchToFill, c.Bg != null);

            // ArUco tiles (white tile, 6x6 marker centred, one-cell quiet zone), pixel-exact like layout.marker_tile
            for (int id = 0; id < 4; id++)
            {
                var mr = lay.MarkerRects[id];
                Fill(new Rect(mr.x, mr.y, mr.width, mr.height), Color.white);
                int cell = Math.Max(1, mr.width / 8), inner = cell * 6, off = (mr.width - inner) / 2;
                var bits = ExperimentArucoTiles.Get(id);
                for (int r = 0; r < 6; r++)
                    for (int cc = 0; cc < 6; cc++)
                        if (!bits[r, cc])
                            Fill(new Rect(mr.x + off + cc * cell, mr.y + off + r * cell, cell, cell), Color.black);
            }

            // label text, fitted into the text rect
            var tr = lay.TextRect;
            int size = Math.Max(8, (int)(tr.height * 0.72));
            Vector2 sz;
            while (true)
            {
                _style.fontSize = size;
                sz = _style.CalcSize(new GUIContent(c.Text));
                if (sz.x <= tr.width || size <= 8) break;
                size--;
            }
            GUI.color = Color.white;
            GUI.Label(new Rect(tr.x, tr.y + (tr.height - sz.y) / 2f, Math.Max(sz.x, tr.width), sz.y), c.Text, _style);

            // code strip: gray strip + 18 cells
            double cs = lay.CodeCell, pitch = lay.CodePitch, pad = (pitch - cs) / 2;
            Fill(new Rect((int)(lay.CodeX0 - pad), (int)(lay.CodeYc - cs / 2 - pad),
                (int)(ExperimentDisplayLayout.CodeCells * pitch + pad), (int)(cs + 2 * pad)), new Color32(128, 128, 128, 255));
            int cw = (int)Math.Round(cs);
            for (int i = 0; i < ExperimentDisplayLayout.CodeCells; i++)
            {
                double cx = lay.CodeX0 + i * pitch + cs / 2.0;
                Fill(new Rect((int)(cx - cs / 2), (int)(lay.CodeYc - cs / 2), cw, cw), c.Bits[i] == 1 ? Color.white : Color.black);
            }

            if (debugMarkers)
            {
                Color[] cols = { Color.red, Color.green, new Color(0.2f, 0.5f, 1f) };
                for (int i = 0; i < 3; i++)
                {
                    if (!c.Kv[i]) continue;
                    Fill(new Rect(c.Kx[i] - 14, c.Ky[i] - 1, 29, 3), cols[i]);
                    Fill(new Rect(c.Kx[i] - 1, c.Ky[i] - 14, 3, 29), cols[i]);
                }
            }
            GUI.color = Color.white;
        }
    }
}
