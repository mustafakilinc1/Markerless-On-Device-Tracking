using System;
using System.Collections;
using System.Globalization;
using System.IO;
using Meta.XR;
using QuestInference;
using UnityEngine;

/// <summary>
/// Reads the Quest passthrough camera directly through Camera2 (Assets/Plugins/Android/CamDirectProbe.java).
///
/// Mode file: &lt;persistentDataPath&gt;/camdirect.txt   (absent or "0" = OFF, nothing runs, MRUK as today)
///   "1"   probe runs beside MRUK PassthroughCameraAccess (tests concurrent camera open; MRUK loses the camera)
///   "2"   probe runs with MRUK's camera NOT enabled (CameraFrameProvider skips enabling it, so the
///         tracker gets no frames in this mode). Pixels unused: latency/exposure statistics only.
///   "3"   DIRECT PIPELINE: MRUK's camera is not enabled; the Camera2 ImageReader callback hands every YUV
///         frame to native preprocessing + qinfer on the camera thread (CamDirectNative.nativeOnFrame).
///         ForearmKeypointDetector (partial file ForearmKeypointDetector.Direct.cs) chooses the crop on the
///         main thread, posts it, and consumes the result. Needs the qinfer engine.
/// Optional extra tokens after the mode digit, space separated:
///   fps=60    CONTROL_AE_TARGET_FPS_RANGE [60,60] (falls back to the best range with that upper bound)
///   exp=8     manual exposure in ms (AE off; also sets frame duration if fps= given)
///   iso=800   sensitivity for manual exposure (default 800, clamped to the device range)
///   pos=left|right   which passthrough camera (default right = what CameraFrameProvider uses)
///   id=51     force a Camera2 id
///   size=1280x960    stream size (default 1280x960)
/// Mode 3 only:
///   yuv=0..3  YUV->RGB matrix (0 BT.601 full, 1 BT.601 limited, 2 BT.709 full, 3 BT.709 limited; default 0)
///   flags=N   native preprocess flags (bit0 mirror X, bit1 flip Y, bit2 gamma-space filter; default 0)
///   parity[=S]  CPU-vs-GPU preprocess parity check every S seconds (bare "parity" = 10; parity=0 or absent = off).
///               Suppressed while cycle= is active (the check adds ~30 ms of main-thread work and would distort A/B timing).
///   cycle[=S]   rotate configs A..E, each held S seconds (default 20), switching only between requests; see
///               ForearmKeypointDetector.Direct.cs (DirectCycle). A = block only while RUNNING, spin on, 4 threads;
///               B = block while PENDING too; C = B + spin off; D = C + 1 thread; E = C + GPU flush before blocking.
///   ethreads=N  worker threads for config E (default 4)
///   blockpend=0 without cycle=: block the main thread only while RUNNING, not while PENDING (default 1)
///   dump      save one direct RGB frame as PNG to &lt;persistentDataPath&gt;/camdump/direct_*.png ~8 s after start
/// Examples:  "1"   "2 fps=60"   "3 fps=60 yuv=0 flags=0"   "3 fps=60 parity=5 dump"
/// Log lines are tagged [CamDirect] (Unity log) and CamDirect (logcat from Java).
/// </summary>
public static class CamDirect
{
    /// <summary>True when camdirect.txt asks for mode 2 or 3: CameraFrameProvider must not enable MRUK's camera.</summary>
    public static bool DisableMruk { get; private set; }

    public static int Mode { get; private set; }

    /// <summary>Mode 3: frames are processed natively on the camera thread.</summary>
    public static bool Direct => Mode == 3;

    /// <summary>Mode 3: the Java camera has been handed the native session and is (being) opened.</summary>
    public static bool NativeAttached { get; private set; }

    /// <summary>Mode 3 parity interval in seconds (0 = off).</summary>
    public static float ParityIntervalSec { get; private set; } = 10f;

    /// <summary>Mode 3: save one direct RGB frame ~8 s after start.</summary>
    public static bool DumpRequested { get; private set; }

    /// <summary>Camera frames delivered to the Java callback so far (polled 5x/s by the runner).</summary>
    public static long TotalFrames { get; private set; }

    /// <summary>Requested stream size (size= token, default 1280x960).</summary>
    public static int FrameWidth { get; private set; } = 1280;
    public static int FrameHeight { get; private set; } = 960;

    public static int YuvMatrix { get; private set; }
    /// <summary>Native qi_direct_config flags. Default 0x100 = worker spin off, 4 threads (config C, the winner of
    /// the 12/3 worn A/B: preprocess 3.1 ms vs 6.0 with spin on). A flags= token replaces it entirely.</summary>
    public static int NativeFlags { get; private set; } = 0x100;

    /// <summary>cycle= token: seconds each A..E config is held (0 = no cycling).</summary>
    public static float CycleSec { get; private set; }

    /// <summary>ethreads= token: native preprocess threads for config E.</summary>
    public static int EThreads { get; private set; } = 4;
    /// <summary>blockpend=0: without cycle=, the main thread does not block while a direct request is only PENDING
    /// (waiting for the camera); it blocks only while RUNNING. Latency loop 12/11. Default 1 (config C).</summary>
    public static bool BlockPending { get; private set; } = true;

    /// <summary>The detector's qinfer session, registered once it exists (mode 3 waits for it).</summary>
    public static QinferSession Session { get; private set; }

    /// <summary>Registers the detector's qinfer session. At startup mode 3's boot coroutine picks it up; once the
    /// camera is already streaming (runtime model switch) the new session is attached to the camera thread here.</summary>
    public static void RegisterSession(QinferSession session)
    {
        Session = session;
#if UNITY_ANDROID && !UNITY_EDITOR
        if (session != null && s_direct != null && !NativeAttached) s_direct.Attach(session);
#endif
    }

    /// <summary>Detaches the session from the camera thread. When this returns, no camera frame is running on
    /// it any more (CamDirectProbe.setNativeSession is synchronized with nativeOnFrame), so it may be disposed.</summary>
    public static void UnregisterSession(QinferSession session)
    {
        if (session == null || Session != session) return;
        Session = null;
        NativeAttached = false;
#if UNITY_ANDROID && !UNITY_EDITOR
        s_direct?.Detach();
#endif
    }

#if UNITY_ANDROID && !UNITY_EDITOR
    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.BeforeSceneLoad)]
    private static void Boot()
    {
        try
        {
            string f = Path.Combine(Application.persistentDataPath, "camdirect.txt");
            if (!File.Exists(f)) return;
            string[] tok = File.ReadAllText(f).Trim().ToLowerInvariant()
                .Split(new[] { ' ', '\t', '\r', '\n' }, StringSplitOptions.RemoveEmptyEntries);
            if (tok.Length == 0 || !int.TryParse(tok[0], out int mode)) return;
            if (mode < 1)
            {
                // "0 vision": mode 0 as today, only switches vision tracking on (unworn device tests).
                if (Array.IndexOf(tok, "vision") < 0) return;
                var vgo = new GameObject("CamDirectVision");
                UnityEngine.Object.DontDestroyOnLoad(vgo);
                vgo.AddComponent<Runner>().Init(0, tok);
                return;
            }
            Mode = Mathf.Clamp(mode, 1, 3);
            DisableMruk = Mode >= 2;
            var go = new GameObject("CamDirect");
            UnityEngine.Object.DontDestroyOnLoad(go);
            go.AddComponent<Runner>().Init(Mode, tok);
        }
        catch (Exception e) { Debug.LogWarning($"[CamDirect] boot failed: {e.Message}"); }
    }

    private static Runner s_direct;   // mode 3 runner once the camera is streaming with a native session

    private class Runner : MonoBehaviour
    {
        public void Attach(QinferSession session)
        {
            try
            {
                int st = session.DirectConfig(YuvMatrix, NativeFlags);
                long h = session.NativeHandle;
                _probe.Call("setNativeSession", h);
                NativeAttached = h != 0;
                Debug.Log($"[CamDirect] mode 3: re-attached session 0x{h:X} (qi_direct_config -> {st})");
            }
            catch (Exception e) { Debug.LogWarning($"[CamDirect] mode 3: re-attach failed: {e.Message}"); }
        }

        public void Detach()
        {
            try { _probe?.Call("setNativeSession", 0L); }
            catch (Exception e) { Debug.LogWarning($"[CamDirect] mode 3: detach failed: {e.Message}"); }
        }

        private int _mode, _fps, _expMs, _iso, _w = 1280, _h = 960;
        private string _pos = "right", _id = "";
        private AndroidJavaObject _probe;

        public void Init(int mode, string[] tok)
        {
            _mode = mode;
            for (int i = 1; i < tok.Length; i++)
            {
                int eq = tok[i].IndexOf('=');
                if (eq < 0)
                {
                    if (tok[i] == "dump") DumpRequested = true;
                    else if (tok[i] == "parity") ParityIntervalSec = 10f;
                    else if (tok[i] == "cycle") CycleSec = 20f;
                    continue;
                }
                string k = tok[i].Substring(0, eq), v = tok[i].Substring(eq + 1);
                switch (k)
                {
                    case "fps": int.TryParse(v, out _fps); break;
                    case "exp": int.TryParse(v, out _expMs); break;
                    case "iso": int.TryParse(v, out _iso); break;
                    case "pos": _pos = v; break;
                    case "id": _id = v; break;
                    case "yuv": { int.TryParse(v, out int y); YuvMatrix = Mathf.Clamp(y, 0, 3); break; }
                    case "flags": { int.TryParse(v, out int fl); NativeFlags = fl; break; }
                    case "parity": { float.TryParse(v, NumberStyles.Float, CultureInfo.InvariantCulture, out float p); ParityIntervalSec = Mathf.Max(0f, p); break; }
                    case "cycle": { float.TryParse(v, NumberStyles.Float, CultureInfo.InvariantCulture, out float cy); CycleSec = cy > 0f ? Mathf.Max(5f, cy) : 0f; break; }
                    case "ethreads": { int.TryParse(v, out int et); EThreads = Mathf.Clamp(et, 1, 8); break; }
                    case "blockpend": BlockPending = v != "0"; break;
                    case "size":
                        var p2 = v.Split('x');
                        if (p2.Length == 2) { int.TryParse(p2[0], out _w); int.TryParse(p2[1], out _h); }
                        break;
                }
            }
            FrameWidth = _w; FrameHeight = _h;
            _vision = Array.IndexOf(tok, "vision") >= 0;
            if (_mode == 0) StartCoroutine(VisionOnly());
            else StartCoroutine(Run());
        }

        private bool _vision;

        /// <summary>Token "vision": turn vision tracking on after the scene is up (no controller needed).</summary>
        private IEnumerator VisionOnly()
        {
            Debug.Log("[CamDirect] mode 0 + vision token: MRUK stays as today; only vision tracking is switched on.");
            yield return VisionOn();
        }

        private IEnumerator VisionOn()
        {
            yield return new WaitForSecondsRealtime(8f);
            var fusion = FindFirstObjectByType<KalmanPoseFusion>();
            if (fusion == null) { Debug.LogWarning("[CamDirect] vision token: no KalmanPoseFusion in the scene."); yield break; }
            fusion.SetVisionTracking(true);
            Debug.Log("[CamDirect] vision token: vision tracking switched ON.");
        }

        private IEnumerator Run()
        {
            if (_vision) StartCoroutine(VisionOn());
            Debug.Log($"[CamDirect] mode={_mode} fps={_fps} exp={_expMs}ms iso={_iso} pos={_pos} id='{_id}' size={_w}x{_h}" +
                (_mode == 3 ? $" yuv={YuvMatrix} flags={NativeFlags} parity={ParityIntervalSec}s dump={DumpRequested} cycle={CycleSec}s" : ""));
            const string cam = "android.permission.CAMERA";
            if (!UnityEngine.Android.Permission.HasUserAuthorizedPermission(cam))
            {
                UnityEngine.Android.Permission.RequestUserPermission(cam);
                float t0 = Time.realtimeSinceStartup;
                while (!UnityEngine.Android.Permission.HasUserAuthorizedPermission(cam) && Time.realtimeSinceStartup - t0 < 30f)
                    yield return null;
            }
            Debug.Log($"[CamDirect] CAMERA permission={UnityEngine.Android.Permission.HasUserAuthorizedPermission(cam)} " +
                      $"HEADSET_CAMERA={UnityEngine.Android.Permission.HasUserAuthorizedPermission("horizonos.permission.HEADSET_CAMERA")}");

            // Let MRUK open first (mode 1) so a concurrent-open conflict is visible; mode 2 just waits
            // for CameraFrameProvider's init (which then does not enable MRUK's camera).
            yield return new WaitForSecondsRealtime(_mode == 1 ? 6f : 3f);

            long nativeSession = 0;
            if (_mode == 3)
            {
                // The qinfer session is created asynchronously by the detector (file copy + engine build).
                float t0 = Time.realtimeSinceStartup;
                while (Session == null && Time.realtimeSinceStartup - t0 < 120f) yield return null;
                if (Session == null)
                {
                    Debug.LogWarning("[CamDirect] mode 3: no qinfer session after 120 s; direct pipeline not started.");
                    yield break;
                }
                try
                {
                    int st = Session.DirectConfig(YuvMatrix, NativeFlags);
                    nativeSession = Session.NativeHandle;
                    Debug.Log($"[CamDirect] mode 3: qi_direct_config(yuv={YuvMatrix}, flags={NativeFlags}) -> {st}; session=0x{nativeSession:X}");
                }
                catch (Exception e)
                {
                    Debug.LogWarning($"[CamDirect] mode 3: native direct API missing ({e.GetType().Name}: {e.Message}).");
                    yield break;
                }
            }

            try
            {
                using (var up = new AndroidJavaClass("com.unity3d.player.UnityPlayer"))
                using (var act = up.GetStatic<AndroidJavaObject>("currentActivity"))
                {
                    _probe = new AndroidJavaObject("com.unity.mrtrainer.CamDirectProbe", act);
                }
                if (_mode != 3) Debug.Log("[CamDirect] capability dump:\n" + _probe.Call<string>("describe"));
                if (nativeSession != 0) _probe.Call("setNativeSession", nativeSession);
                _probe.Call("start", _pos, _id, _w, _h, _fps, _expMs, _iso);
                if (nativeSession != 0) NativeAttached = true;
                if (_mode == 3) s_direct = this;
            }
            catch (Exception e)
            {
                Debug.LogWarning($"[CamDirect] start failed: {e}");
                yield break;
            }

            bool mrukPlaying = false;
            float last = Time.realtimeSinceStartup;
            while (true)
            {
                yield return new WaitForSecondsRealtime(5f);
                float now = Time.realtimeSinceStartup;
                try
                {
                    mrukPlaying = false;
                    var pca = FindFirstObjectByType<PassthroughCameraAccess>();
                    if (pca != null) mrukPlaying = pca.enabled && pca.IsPlaying;
                    string s = _probe.Call<string>("drain", (double)(now - last));
                    Debug.Log($"[CamDirect] mrukOpen={(mrukPlaying ? "yes" : "no")} (concurrent={(mrukPlaying ? "yes" : "no")}) {s}");
                }
                catch (Exception e) { Debug.LogWarning($"[CamDirect] drain failed: {e.Message}"); }
                last = now;

                // 12/11: doffing the headset makes Android disable the camera (onError code=3 DISABLED), the Java
                // probe parks in status=failed/disconnected and never reopens, so vision stayed on with cam=0 fps and
                // no detections until the app was restarted. Reopen it every poll while the app has focus.
                try
                {
                    string st = _probe.Call<string>("status");
                    if ((st == "failed" || st == "disconnected") && Application.isFocused)
                    {
                        string err = _probe.Call<string>("error");
                        _probe.Call("stop");
                        _probe.Call("start", _pos, _id, _w, _h, _fps, _expMs, _iso);
                        string msg = $"camera was {st} ({err}); restarted Camera2 probe (restart #{++_camRestarts})";
                        Debug.LogWarning($"[CamDirect] {msg}");
                        Tracking.HeadsetSessionLog.RecordEvent("camera_restart", msg);
                    }
                }
                catch (Exception e) { Debug.LogWarning($"[CamDirect] camera restart failed: {e.Message}"); }
            }
        }

        private int _camRestarts;
        private float _nextTotalPoll;
        private void Update()
        {
            if (_probe == null || !NativeAttached || Time.realtimeSinceStartup < _nextTotalPoll) return;
            _nextTotalPoll = Time.realtimeSinceStartup + 0.2f;
            try { TotalFrames = _probe.Call<long>("totalFrames"); } catch { }
        }

        private void OnDestroy()
        {
            if (s_direct == this) s_direct = null;
            NativeAttached = false;
            try { _probe?.Call("stop"); } catch { }
        }

        private void OnApplicationQuit()
        {
            NativeAttached = false;
            try { _probe?.Call("stop"); } catch { }
        }
    }
#endif
}
