using System;
using System.IO;
using System.Reflection;
using System.Threading.Tasks;
using QuestInference;
using Unity.InferenceEngine;
using UnityEngine;
using UnityEngine.Rendering;
using Debug = UnityEngine.Debug;

/// <summary>
/// Direct-camera pipeline (camdirect.txt mode 3), detector side. See CamDirect.cs and
/// Tools/QuestInference (contract: qi_direct_*).
///
/// Per detection: the main thread picks the crop with the SAME code as the MRUK path (ChooseCrop, run on a
/// "predicted" frame whose pose is the current head pose + lens offset, since the real frame does not exist
/// yet) and posts it with the 8-float view vector. The Java ImageReader callback hands the next YUV frame to
/// native code, which preprocesses and runs qinfer on the camera thread. The main thread polls the result in
/// Update, LateUpdate and onBeforeRender and runs the unchanged result path (FinishInference) with the frame
/// rebuilt at the SENSOR timestamp: camera-to-world from the head pose at that time, timestamps mapped into
/// Unity's realtimeSinceStartup base.
///
/// Mode 0 (MRUK) never reaches any of this: every entry point returns at once unless CamDirect.Direct.
/// </summary>
public partial class ForearmKeypointDetector
{
    // ── Request / result bookkeeping ────────────────────────────
    private bool _dirHooked, _dirStarted, _dirBroken;
    private bool _dirPosted;
    private int _dirNextId = 1, _dirPostedId;
    private float _dirPostedAt;
    private readonly float[] _dirView = new float[ModelViewFeatures.Length];
    private int _dirTimeouts;
    private float _dirLastWarnTime = float.NegativeInfinity;
    private bool _dirLoggedDisabledCapture;
    private long _dirLastCamTotal;

    // ── Calibration (from CameraFrameProvider.DirectCalib) ──────
    private CameraIntrinsics _dirIntrinsics;
    private Vector3 _dirLensPos;
    private Quaternion _dirLensRot = Quaternion.identity;
    private int _dirFrameW = 1280, _dirFrameH = 960;

    // ── Clock: monotonic ns -> Unity realtimeSinceStartup ───────
    private double _dirClockOffset;
    private bool _dirClockValid;

    private double NsToUnity(long ns) => ns * 1e-9 + _dirClockOffset;

    // ── Pose at capture ─────────────────────────────────────────
    // Option A: MRUK's native GetHeadsetPoseAtTime(monotonic ns) via reflection (what
    // PassthroughCameraAccess.GetCameraPose uses, but callable while the component is disabled).
    // Option C: ring buffer of OVR head poses interpolated at the sensor time. Both are always computed once
    // A works, to log how far apart they are; A is used only if it passes the startup agreement test.
    private Delegate _dirPoseDelegate;
    private int _dirPoseSource;                 // 0 = undecided, 1 = mruk-native, 2 = ring
    private struct HeadSample { public long Ns; public Vector3 Pos; public Quaternion Rot; }
    private const int RingSize = 256;
    private readonly HeadSample[] _dirRing = new HeadSample[RingSize];
    private int _dirRingHead, _dirRingCount;
    private long _dirRingLastNs;
    // Pose diagnostics window ([CamPose] line every 5 s)
    private int _pdN;
    private double _pdRotSum, _pdPosSum, _pdAgeSum;
    private float _pdRotMax, _pdPosMax;
    private float _pdWindowStart;

    // ── Parity / dump ───────────────────────────────────────────
    private float _dirParityNext = float.PositiveInfinity;
    private bool _dirDumpPending;
    private float _dirDumpAt = float.PositiveInfinity;
    private float _dirCamdumpCheck;
    private int _dirDebugArmedId;
    private bool _dirDebugForParity, _dirDebugForDump;
    private byte[] _dirRgb;
    private RenderTexture _dirParityRT;

    // ── Debug camera view (mode 3) ──────────────────────────────
    // Mode 0 shows the de-normalised 192x192 crop the model sees (cropDisplayTex, fed from preprocessRT, which the
    // direct path never renders). Native writes the same picture at <= 5 Hz right after publishing a result.
    private Texture2D _dirPreviewTex;
    private byte[] _dirPreviewBuf;
    private bool _dirPreviewOn;
    private const int DirectPreviewIntervalMs = 200;
    private const int DirectWaitMs = 40;
    private GameObject _dirEarlyGo;
    public Texture DirectPreviewTexture => _dirPreviewTex;

    /// <summary>Runs first in the frame (execution order -32000) in mode 3 only; see DirectWaitIfRunning.</summary>
    [DefaultExecutionOrder(-32000)]
    private sealed class DirectEarlyTicker : MonoBehaviour
    {
        public ForearmKeypointDetector Owner;
        private void Update() { if (Owner != null) Owner.DirectTick(); }
    }

    // ────────────────────────────────────────────────────────────

    private void DirectShutdown()
    {
        if (_dirHooked) { Application.onBeforeRender -= DirectTick; _dirHooked = false; }
        if (CamDirect.Direct)
        {
            try { _qSession?.DirectCancel(); } catch { }
            CamDirect.UnregisterSession(_qSession);
        }
        if (_dirParityRT != null) { _dirParityRT.Release(); Destroy(_dirParityRT); _dirParityRT = null; }
        if (_dirPreviewTex != null) { Destroy(_dirPreviewTex); _dirPreviewTex = null; }
        if (_cfgFlushRT != null) { _cfgFlushRT.Release(); Destroy(_cfgFlushRT); _cfgFlushRT = null; }
        if (_dirEarlyGo != null) { Destroy(_dirEarlyGo); _dirEarlyGo = null; }
    }

    /// <summary>
    /// If the camera thread is RUNNING (preprocess + qinfer in flight), block here until it finishes (bounded) and
    /// let the caller consume the result immediately. Same reason as BlockForQinferResult in mode 0: while qinfer
    /// runs, Unity's own GPU work (render passes, splat sort, UI) contends with it on the one GPU -- the first worn
    /// test measured compute 19-21 ms with inference overlapping rendering vs 12.3 ms when the main thread blocks --
    /// and a result that sits until the next poll point adds to collect. Frame rate does not matter here, latency
    /// does. Never wait while only PENDING (the request is waiting for the camera): that would just freeze the
    /// main thread for up to a camera frame interval for nothing.
    /// </summary>
    private void DirectWaitIfRunning(QinferSession sess)
    {
        if (_cfgBlockPending)
        {
            // Block through PENDING as well, bounded to DirectBlockBudgetMs since the post; after that this request
            // falls back to the running-only behaviour below.
            float rem = DirectBlockBudgetMs - (Time.realtimeSinceStartup - _dirPostedAt) * 1000f;
            if (rem >= 1f) { sess.DirectWaitDone(Mathf.CeilToInt(rem)); return; }
        }
        if (sess.DirectState == 2) sess.DirectWait(DirectWaitMs);
    }

    // ── A/B config cycle (camdirect.txt cycle=S) ────────────────
    // A: block only while RUNNING, spin on, 4 threads (the pre-G behaviour)
    // B: block while PENDING too (<= DirectBlockBudgetMs), spin on, 4 threads
    // C: B, worker spin off
    // D: C, 1 thread
    // E: C with CamDirect.EThreads threads + a GPU flush (1x1 readback) before posting
    // Without cycle= the behaviour is C (block while pending; spin off via CamDirect.NativeFlags' default) and no
    // cfg tag is logged. 12/3 worn A/B: B-E compute 12.1 ms vs A 30.4; C/E preprocess 3.1 ms; E's flush adds nothing.
    private const float DirectBlockBudgetMs = 60f;
    private const int FlagThreadsMask = 0xF << 4, FlagNoSpin = 0x100;
    private int _cfgIdx = -1;
    private float _cfgUntil;
    private bool _cfgBlockPending = CamDirect.BlockPending, _cfgGpuFlush;
    private RenderTexture _cfgFlushRT;

    /// <summary>"A".."E" while cycling, "-" otherwise. Appended to every [TrackingPerf] line.</summary>
    private string DirectCfgTag => CamDirect.CycleSec > 0f && _cfgIdx >= 0 ? ((char)('A' + _cfgIdx)).ToString() : "-";

    /// <summary>Called only with nothing posted/in flight: the native flags are atomics read at the start of the
    /// next request, so changing them here cannot race an in-progress preprocess.</summary>
    private void DirectCycleTick(QinferSession sess)
    {
        if (CamDirect.CycleSec <= 0f || sess.DirectState != 0) return;
        float now = Time.realtimeSinceStartup;
        if (_cfgIdx >= 0 && now < _cfgUntil) return;
        _cfgIdx = (_cfgIdx + 1) % 5;
        int flags = CamDirect.NativeFlags & ~(FlagThreadsMask | FlagNoSpin);
        _cfgBlockPending = _cfgIdx >= 1;
        _cfgGpuFlush = _cfgIdx == 4;
        if (_cfgIdx >= 2) flags |= FlagNoSpin;
        if (_cfgIdx == 3) flags |= 1 << 4;
        if (_cfgIdx == 4) flags |= (Mathf.Clamp(CamDirect.EThreads, 1, 8) & 0xF) << 4;
        int st = sess.DirectConfig(CamDirect.YuvMatrix, flags);
        _cfgUntil = now + CamDirect.CycleSec;
        // Align the 5 s perf windows with the switch: the partial window of the previous config is dropped.
        _perf = new PerfWindow { StartTime = now, StartFrame = Time.frameCount };
        int thr = (flags >> 4) & 0xF;
        Debug.Log($"[CamDirect] cycle -> cfg={DirectCfgTag} blockPending={_cfgBlockPending} gpuFlush={_cfgGpuFlush} " +
            $"spin={((flags & FlagNoSpin) == 0 ? "on" : "off")} threads={(thr == 0 ? 4 : thr)} " +
            $"flags={flags} hold={CamDirect.CycleSec}s (qi_direct_config -> {st})");
    }

    /// <summary>Idle the GPU before the request is posted: a 1x1 readback completes only after everything Unity
    /// has already submitted, and with the main thread then blocked nothing new is submitted until the result.</summary>
    private void DirectGpuFlush()
    {
        try
        {
            if (_cfgFlushRT == null)
            {
                _cfgFlushRT = new RenderTexture(1, 1, 0, RenderTextureFormat.ARGB32) { name = "CamDirectFlushRT" };
                _cfgFlushRT.Create();
            }
            var rq = AsyncGPUReadback.Request(_cfgFlushRT, 0, TextureFormat.RGBA32);
            rq.WaitForCompletion();
        }
        catch (Exception e) { _cfgGpuFlush = false; Debug.LogWarning($"[CamDirect] GPU flush disabled: {e.Message}"); }
    }

    private void DirectPreviewTick(QinferSession sess)
    {
        bool want = VisualizeHeatmaps;
        if (want != _dirPreviewOn)
        {
            _dirPreviewOn = want;
            sess.DirectSetPreview(want ? DirectPreviewIntervalMs : 0);
        }
        if (!want) return;
        if (_dirPreviewBuf == null) _dirPreviewBuf = new byte[192 * 192 * 4];
        if (!sess.DirectGetPreview(_dirPreviewBuf, out _)) return;
        if (_dirPreviewTex == null)
        {
            _dirPreviewTex = new Texture2D(192, 192, TextureFormat.RGBA32, false, false)
            {
                filterMode = FilterMode.Bilinear, wrapMode = TextureWrapMode.Clamp, name = "DirectCropPreview"
            };
        }
        _dirPreviewTex.LoadRawTextureData(_dirPreviewBuf);
        _dirPreviewTex.Apply(false);
    }

    /// <summary>Entry point, called from Update, LateUpdate and onBeforeRender. No-op unless mode 3.</summary>
    private void DirectTick()
    {
        if (!CamDirect.Direct || _dirBroken) return;
        if (!_dirHooked) { Application.onBeforeRender += DirectTick; _dirHooked = true; }

        try
        {
            SampleClockAndHead();
            if (!IsRunning || !isInitialized) return;
            var sess = _qSession;
            if (sess == null || !_qActive || !CamDirect.NativeAttached) return;
            if (!_dirStarted && !DirectStart()) return;
            if (_dirEarlyGo == null)
            {
                _dirEarlyGo = new GameObject("DirectEarlyTicker") { hideFlags = HideFlags.HideAndDontSave };
                _dirEarlyGo.AddComponent<DirectEarlyTicker>().Owner = this;
            }

            // cam= (camera callbacks per second) comes from the Java side.
            long total = CamDirect.TotalFrames;
            if (_dirLastCamTotal != 0 && total > _dirLastCamTotal) _perf.CameraFrames += (int)(total - _dirLastCamTotal);
            _dirLastCamTotal = total;

            if (_dirPosted) { DirectWaitIfRunning(sess); DirectPoll(sess); }
            if (!_dirPosted)
            {
                DirectCycleTick(sess);
                DirectMaybePost(sess);
                // Block right after posting (config B..E) so Unity submits nothing while the frame arrives.
                if (_dirPosted && _cfgBlockPending) { DirectWaitIfRunning(sess); DirectPoll(sess); }
            }
            DirectPreviewTick(sess);
            TickPoseSummary();
        }
        catch (Exception ex)
        {
            _dirBroken = true;
            Debug.LogError($"[CamDirect] direct pipeline disabled: {ex}");
            _dirPosted = false;
            _inferPending = false;
        }
    }

    private bool DirectStart()
    {
        if (cameraProvider == null || cameraProvider.DirectCalib.SensorIntrinsics.width <= 0 || !_dirClockValid) return false;
        _dirFrameW = CamDirect.FrameWidth; _dirFrameH = CamDirect.FrameHeight;
        var calib = cameraProvider.DirectCalib;
        _dirLensPos = calib.LensPosition;
        _dirLensRot = calib.LensRotation;
        _dirIntrinsics = cameraProvider.ScaledIntrinsics(_dirFrameW, _dirFrameH);

        try
        {
            var funcs = typeof(Meta.XR.PassthroughCameraAccess).Assembly.GetType("Meta.XR.MRUtilityKit.MRUKNativeFuncs");
            var field = funcs?.GetField("GetHeadsetPoseAtTime", BindingFlags.Static | BindingFlags.NonPublic | BindingFlags.Public);
            _dirPoseDelegate = field?.GetValue(null) as Delegate;
        }
        catch (Exception e) { Debug.LogWarning($"[CamPose] reflection failed: {e.Message}"); }

        _dirStarted = true;
        _pdWindowStart = Time.realtimeSinceStartup;
        float now = Time.realtimeSinceStartup;
        // Parity does a GPU preprocess + an extra qinfer run on the main thread (~30 ms): never while cycling.
        _dirParityNext = CamDirect.ParityIntervalSec > 0f && CamDirect.CycleSec <= 0f ? now + 6f : float.PositiveInfinity;
        _dirDumpPending = false;
        if (CamDirect.DumpRequested) _dirDumpAt = now + 8f;
        Debug.Log($"[CamDirect] detector side ready: frame {_dirFrameW}x{_dirFrameH} intrinsics fx={_dirIntrinsics.fx:F1} fy={_dirIntrinsics.fy:F1} " +
            $"cx={_dirIntrinsics.cx:F1} cy={_dirIntrinsics.cy:F1} lensPos=({_dirLensPos.x:F3},{_dirLensPos.y:F3},{_dirLensPos.z:F3}) " +
            $"calib={(calib.FromFile ? "file" : "FALLBACK")} nativeDelegate={(_dirPoseDelegate != null ? "found" : "MISSING")} " +
            $"parity={(CamDirect.ParityIntervalSec > 0f ? CamDirect.ParityIntervalSec + "s" + (CamDirect.CycleSec > 0f ? " (suppressed by cycle)" : "") : "off")} dump={CamDirect.DumpRequested} cycle={CamDirect.CycleSec}s");
        if (captureRealFrames && !_dirLoggedDisabledCapture)
        {
            _dirLoggedDisabledCapture = true;
            Debug.LogWarning("[CamDirect] mode 3: full-frame capture, secondary camera and the GPU preprocess are disabled.");
        }
        return true;
    }

    // ── Clock and head-pose ring ────────────────────────────────

    private void SampleClockAndHead()
    {
        long n0;
        try { n0 = QinferSession.NowNs(); }
        catch (Exception e)
        {
            _dirBroken = true;
            Debug.LogError($"[CamDirect] qi_now_ns unavailable ({e.GetType().Name}); the native library lacks the direct API.");
            return;
        }
        double u = Time.realtimeSinceStartupAsDouble;
        _dirClockOffset = u - n0 * 1e-9;
        _dirClockValid = true;

        if (cameraProvider == null || n0 - _dirRingLastNs < 1_500_000) return;
        _dirRingLastNs = n0;
        var (hp, hr) = cameraProvider.GetHeadPose();
        _dirRingHead = (_dirRingHead + 1) % RingSize;
        _dirRing[_dirRingHead] = new HeadSample { Ns = n0, Pos = hp, Rot = hr };
        if (_dirRingCount < RingSize) _dirRingCount++;
    }

    /// <summary>Option C: OVR head pose interpolated at the sensor time, then the lens offset.</summary>
    private bool PoseFromRing(long ns, out Vector3 camPos, out Quaternion camRot)
    {
        camPos = default; camRot = Quaternion.identity;
        if (_dirRingCount < 2) return false;
        // newest -> oldest until the sample at or before ns
        int newer = _dirRingHead;
        if (ns >= _dirRing[newer].Ns)
        {
            var s = _dirRing[newer];
            camPos = s.Pos + s.Rot * _dirLensPos; camRot = s.Rot * _dirLensRot;
            return true;
        }
        for (int k = 1; k < _dirRingCount; k++)
        {
            int older = (_dirRingHead - k + RingSize) % RingSize;
            if (_dirRing[older].Ns <= ns)
            {
                var a = _dirRing[older]; var b = _dirRing[newer];
                float t = b.Ns > a.Ns ? (float)((ns - a.Ns) / (double)(b.Ns - a.Ns)) : 0f;
                Vector3 p = Vector3.Lerp(a.Pos, b.Pos, t);
                Quaternion r = Quaternion.Slerp(a.Rot, b.Rot, t);
                camPos = p + r * _dirLensPos; camRot = r * _dirLensRot;
                return true;
            }
            newer = older;
        }
        var oldest = _dirRing[(_dirRingHead - _dirRingCount + 1 + RingSize) % RingSize];
        camPos = oldest.Pos + oldest.Rot * _dirLensPos; camRot = oldest.Rot * _dirLensRot;
        return true;
    }

    /// <summary>Option A: what PassthroughCameraAccess.GetCameraPose() computes, minus its IsPlaying gate.</summary>
    private bool PoseFromNative(long ns, out Vector3 camPos, out Quaternion camRot)
    {
        camPos = default; camRot = Quaternion.identity;
        if (_dirPoseDelegate == null) return false;
        var args = new object[] { ns, Vector3.zero, new Quaternion(0f, 0f, 0f, 0f) };
        _dirPoseDelegate.DynamicInvoke(args);
        var p = (Vector3)args[1];
        var q = (Quaternion)args[2];
        float qn = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
        if (!(qn > 0.5f) || float.IsNaN(p.x) || float.IsNaN(p.y) || float.IsNaN(p.z)) return false;
        // OpenXR right-handed -> Unity (MRUK.FlipZ)
        p = new Vector3(p.x, p.y, -p.z);
        q = new Quaternion(-q.x, -q.y, q.z, q.w).normalized;
        camPos = p + q * _dirLensPos; camRot = q * _dirLensRot;
        return true;
    }

    /// <summary>Camera pose at the sensor time with the source chosen at the first result.</summary>
    private void DirectPoseAt(long ns, out Vector3 pos, out Quaternion rot)
    {
        if (_dirPoseSource == 0) DecidePoseSource();
        bool haveRing = PoseFromRing(ns, out Vector3 rp, out Quaternion rr);
        bool haveNative = false; Vector3 np = default; Quaternion nr = default;
        if (_dirPoseDelegate != null)
        {
            try { haveNative = PoseFromNative(ns, out np, out nr); } catch (Exception) { haveNative = false; }
        }
        if (haveRing && haveNative)
        {
            float rd = Quaternion.Angle(nr, rr);
            float pd = Vector3.Distance(np, rp);
            _pdN++; _pdRotSum += rd; _pdPosSum += pd * 1000f; _pdRotMax = Mathf.Max(_pdRotMax, rd);
            _pdPosMax = Mathf.Max(_pdPosMax, pd * 1000f);
            _pdAgeSum += (QinferSession.NowNs() - ns) / 1e6;
        }
        if (_dirPoseSource == 1 && haveNative) { pos = np; rot = nr; return; }
        if (haveRing) { pos = rp; rot = rr; return; }
        if (haveNative) { pos = np; rot = nr; return; }
        var (hp, hr) = cameraProvider.GetHeadPose();
        pos = hp + hr * _dirLensPos; rot = hr * _dirLensRot;
    }

    private void DecidePoseSource()
    {
        long now = QinferSession.NowNs();
        bool haveNative = false, haveRing = PoseFromRing(now, out Vector3 rp, out Quaternion rr);
        Vector3 np = default; Quaternion nr = default;
        string why = "no delegate";
        if (_dirPoseDelegate != null)
        {
            try
            {
                haveNative = PoseFromNative(now, out np, out nr);
                why = haveNative ? "ok" : "returned a degenerate pose";
            }
            catch (Exception e) { why = e.GetType().Name + ": " + (e.InnerException?.Message ?? e.Message); }
        }
        float rotDiff = haveNative && haveRing ? Quaternion.Angle(nr, rr) : float.NaN;
        float posDiff = haveNative && haveRing ? Vector3.Distance(np, rp) * 1000f : float.NaN;
        bool agree = haveNative && haveRing && rotDiff < 3f && posDiff < 50f;
        _dirPoseSource = agree ? 1 : 2;
        Debug.Log($"[CamPose] pose source = {(agree ? "mruk-native GetHeadsetPoseAtTime (PCA component disabled)" : "head-pose ring buffer (option C)")}; " +
            $"native {(haveNative ? "callable" : "NOT usable (" + why + ")")}; at now: |native-ring| rot={rotDiff:F2} deg pos={posDiff:F1} mm; " +
            $"ring samples={_dirRingCount}");
    }

    private void TickPoseSummary()
    {
        float now = Time.realtimeSinceStartup;
        if (now - _pdWindowStart < 5f) return;
        if (_pdN > 0)
            Debug.Log($"[CamPose] src={(_dirPoseSource == 1 ? "mruk-native" : "ring")} n={_pdN} |native-ring| at sensor ts: " +
                $"rot avg={_pdRotSum / _pdN:F2} max={_pdRotMax:F2} deg, pos avg={_pdPosSum / _pdN:F1} max={_pdPosMax:F1} mm; " +
                $"sensor ts age at consume avg={_pdAgeSum / _pdN:F1} ms");
        _pdN = 0; _pdRotSum = _pdPosSum = _pdAgeSum = 0; _pdRotMax = _pdPosMax = 0;
        _pdWindowStart = now;
    }

    // ── Post ────────────────────────────────────────────────────

    private CameraFrameData DirectPredictedFrame()
    {
        var (hp, hr) = cameraProvider.GetHeadPose();
        Vector3 pos = hp + hr * _dirLensPos;
        Quaternion rot = hr * _dirLensRot;
        return new CameraFrameData
        {
            FrameTexture = null,
            CameraToWorld = Matrix4x4.TRS(pos, rot, Vector3.one),
            Intrinsics = _dirIntrinsics,
            Timestamp = Time.realtimeSinceStartup,
            Width = _dirFrameW,
            Height = _dirFrameH,
            CaptureLagMs = float.NaN,
        };
    }

    private void DirectMaybePost(QinferSession sess)
    {
        if (InferencePaused || RateLimited) return;
        // The camera has users only while vision tracking (or capture, unsupported here) is on, as in mode 0
        // where CameraFrameProvider is disabled otherwise and no frames arrive.
        if (cameraProvider == null || !cameraProvider.enabled) return;
        if (sess.DirectBusy) return;
        if (_cfgGpuFlush) DirectGpuFlush();

        bool visionTracking = capturePoseFusion != null && capturePoseFusion.IsVisionTracking;
        if (!visionTracking)
            RefreshKinematicPoseFromAlignedForearm();

        var frame = DirectPredictedFrame();
        RectInt crop = ChooseCrop(frame, out FrameTrust trust);
        if (crop.width != crop.height && Time.realtimeSinceStartup - _dirLastWarnTime > 5f)
        {
            _dirLastWarnTime = Time.realtimeSinceStartup;
            Debug.LogWarning($"[CamDirect] non-square crop {crop}; using side={crop.width}.");
        }

        if (_modelHasViewInput)
        {
            _pendingViewValid = priorsValid && !ExperimentIgnoreViewInput && ModelViewFeatures.Compute(
                frame.CameraToWorld, frame.Intrinsics, crop, priorWorldRot, _viewScratch);
            if (!_pendingViewValid) Array.Clear(_viewScratch, 0, _viewScratch.Length);
            Array.Copy(_viewScratch, _dirView, _dirView.Length);
        }
        else
        {
            _pendingViewValid = false;
            Array.Clear(_dirView, 0, _dirView.Length);
        }

        float now = Time.realtimeSinceStartup;
        bool armParity = now >= _dirParityNext;
        bool armDump = _dirDumpPending || now >= _dirDumpAt || CamdumpFileRequested(now);
        int id = _dirNextId++;
        if (armParity || armDump)
        {
            sess.DirectArmDebug();
            _dirDebugArmedId = id;
            _dirDebugForParity = armParity;
            _dirDebugForDump = armDump;
            if (armParity) _dirParityNext = now + Mathf.Max(1f, CamDirect.ParityIntervalSec);
            if (armDump) { _dirDumpPending = false; _dirDumpAt = float.PositiveInfinity; }
        }

        int st = sess.DirectSetRequest(id, crop.x, crop.y, crop.width, _dirView);
        if (st != 0)
        {
            Debug.LogWarning($"[CamDirect] qi_direct_set_request failed ({st}): {sess.DirectLastError()}");
            RecordDetectionMiss();
            return;
        }

        _dirPosted = true;
        _dirPostedId = id;
        _dirPostedAt = now;
        _pendingFrame = frame;
        _pendingCrop = crop;
        _pendingTrust = trust;
        _pendingFlip = false;
        _pendingStartTime = now;
        _pendingStartFrame = Time.frameCount;
        _lastDispatchTime = now;
        _inferPending = true;
        _qInFlight = false;
        _qStage = QinferStage.None;
        _perf.Dispatches++;
        _totals.Dispatches++;
    }

    // ── Poll ────────────────────────────────────────────────────

    private void DirectPoll(QinferSession sess)
    {
        var o = _qOutput;
        if (!sess.DirectPoll(out QinferSession.DirectResult res, o))
        {
            if (Time.realtimeSinceStartup - _dirPostedAt > 1.5f)
            {
                sess.DirectCancel();
                _dirPosted = false;
                _inferPending = false;
                _dirTimeouts++;
                if (Time.realtimeSinceStartup - _dirLastWarnTime > 5f)
                {
                    _dirLastWarnTime = Time.realtimeSinceStartup;
                    Debug.LogWarning($"[CamDirect] request {_dirPostedId} got no frame for 1.5 s (timeouts={_dirTimeouts}, " +
                        $"camera frames={CamDirect.TotalFrames}); counted as a detection miss.");
                }
                RecordDetectionMiss();
            }
            return;
        }
        long consumeNs = QinferSession.NowNs();

        if (res.RequestId != _dirPostedId)
        {
            Debug.LogWarning($"[CamDirect] dropped result for request {res.RequestId} (waiting for {_dirPostedId}).");
            return;
        }
        _dirPosted = false;
        _inferPending = false;

        if (res.Status != 0)
        {
            if (Time.realtimeSinceStartup - _dirLastWarnTime > 2f)
            {
                _dirLastWarnTime = Time.realtimeSinceStartup;
                Debug.LogWarning($"[CamDirect] direct inference failed status={res.Status}: {sess.DirectLastError()}");
            }
            RecordDetectionMiss();
            return;
        }

        double sensorU = NsToUnity(res.SensorTsNs);
        double arrivalU = NsToUnity(res.ArrivalNs);
        float lagMs = (res.ArrivalNs - res.SensorTsNs) / 1e6f;
        DirectPoseAt(res.SensorTsNs, out Vector3 camPos, out Quaternion camRot);

        _pendingFrame = new CameraFrameData
        {
            FrameTexture = null,
            CameraToWorld = Matrix4x4.TRS(camPos, camRot, Vector3.one),
            Intrinsics = _dirIntrinsics,
            Timestamp = (float)sensorU,
            Width = res.FrameW > 0 ? res.FrameW : _dirFrameW,
            Height = res.FrameH > 0 ? res.FrameH : _dirFrameH,
            CaptureLagMs = lagMs,
        };
        _pendingCrop = new RectInt(res.CropX, res.CropY, res.CropSide, res.CropSide);
        _pendingStartTime = (float)arrivalU;
        _completedFrames = Time.frameCount - _pendingStartFrame;
        cameraProvider.ReportDirectFrame(lagMs, (float)sensorU);

        // Perf: wait = arrival -> preprocess start; copy = native preprocess; compute = qinfer; collect = hand-off.
        float waitMs = (res.PrepStartNs - res.ArrivalNs) / 1e6f;
        float prepMs = (res.PrepEndNs - res.PrepStartNs) / 1e6f;
        float computeMs = (res.RunEndNs - res.PrepEndNs) / 1e6f;
        float collectMs = (consumeNs - res.RunEndNs) / 1e6f;
        _perf.SumWaitMs += waitMs; _perf.MaxWaitMs = Mathf.Max(_perf.MaxWaitMs, waitMs);
        _totals.SumWaitMs += waitMs;
        _perf.QCount++;
        _perf.SumQCopyMs += prepMs;       _perf.MaxQCopyMs = Mathf.Max(_perf.MaxQCopyMs, prepMs);
        _perf.SumQComputeMs += computeMs; _perf.MaxQComputeMs = Mathf.Max(_perf.MaxQComputeMs, computeMs);
        _perf.SumQCollectMs += collectMs; _perf.MaxQCollectMs = Mathf.Max(_perf.MaxQCollectMs, collectMs);
        _perf.SumCamLagMs += lagMs; _perf.CamLagSamples++;

        if (_hmScratch == null || _hmScratch.Length != o.Heatmaps.Length)
            _hmScratch = new float[o.Heatmaps.Length];
        Array.Copy(o.Heatmaps, _hmScratch, o.Heatmaps.Length);
        float modelAngleDeg = _modelHasAngleOutput ? o.AngleDegrees : float.NaN;
        float[] kpNorm = null;
        if (_modelHasKpNormOutput)
        {
            if (_kpNormScratch == null || _kpNormScratch.Length != o.Keypoints.Length)
                _kpNormScratch = new float[o.Keypoints.Length];
            Array.Copy(o.Keypoints, _kpNormScratch, o.Keypoints.Length);
            kpNorm = _kpNormScratch;
        }
        Vector3 presence = _modelHasPresenceOutput
            ? new Vector3(o.Presence[0], o.Presence[1], o.Presence[2])
            : new Vector3(float.NaN, float.NaN, float.NaN);
        float sigma = _modelHasSigmaOutput ? o.AngleSigmaDegrees : float.NaN;

        int armedId = _dirDebugArmedId;
        bool doParity = armedId == res.RequestId && _dirDebugForParity;
        bool doDump = armedId == res.RequestId && _dirDebugForDump;
        float directAngle = o.AngleDegrees;
        var directKp = (float[])o.Keypoints.Clone();
        var directHm = doParity ? (float[])o.Heatmaps.Clone() : null;

        FinishInference(_hmScratch, modelAngleDeg, kpNorm, presence, sigma);

        if (doParity || doDump)
        {
            _dirDebugArmedId = 0;
            try { DirectDebugCapture(sess, doParity, doDump, directAngle, directKp, directHm); }
            catch (Exception e) { Debug.LogWarning($"[CamParity] failed: {e}"); }
        }
    }

    // ── Parity (a) and colour dump (b) ──────────────────────────

    private bool CamdumpFileRequested(float now)
    {
        if (now < _dirCamdumpCheck) return false;
        _dirCamdumpCheck = now + 1f;
        try
        {
            string f = Path.Combine(Application.persistentDataPath, "camdump.txt");
            if (!File.Exists(f)) return false;
            File.Delete(f);
            return true;
        }
        catch { return false; }
    }

    /// <summary>Runs after a result that was armed with qi_direct_arm_debug.</summary>
    private void DirectDebugCapture(QinferSession sess, bool parity, bool dump,
        float directAngle, float[] directKp, float[] directHm)
    {
        int w = _dirFrameW, h = _dirFrameH;
        if (_dirRgb == null || _dirRgb.Length < w * h * 3) _dirRgb = new byte[w * h * 3];
        var nativeTensor = new float[QinferSession.ImageLength];
        if (!sess.DirectGetDebug(_dirRgb, nativeTensor, out int gw, out int gh, out long ts, out QinferSession.DirectRequest req))
        {
            Debug.LogWarning("[CamParity] qi_direct_get_debug returned no capture.");
            return;
        }
        w = gw; h = gh;

        if (dump) DumpDirectRgb(_dirRgb, w, h);
        if (!parity) return;
        if (sess.DirectBusy) { Debug.LogWarning("[CamParity] direct path busy; skipped."); return; }

        var crop = new RectInt(req.CropX, req.CropY, req.CropSide, req.CropSide);
        var viewArr = new[] { req.V0, req.V1, req.V2, req.V3, req.V4, req.V5, req.V6, req.V7 };

        // (1) native tensor vs the native CPU preprocess of the same RGB (self-consistency of the debug capture)
        var cpuTensor = new float[QinferSession.ImageLength];
        int cpuSt = QinferSession.PreprocessRgb(_dirRgb, w, h, w * 3, crop.x, crop.y, crop.width, CamDirect.NativeFlags, cpuTensor);

        // (2) the existing GPU chain on the same RGB with the same crop
        var gpuTensor = RunGpuPreprocess(_dirRgb, w, h, crop);

        // (3) log tensor differences per channel (plus orientation hints)
        Debug.Log($"[CamParity] req={req.RequestId} crop={crop} ({crop.width}px) ts={ts}");
        LogTensorDiff("native-vs-GPU", nativeTensor, gpuTensor);
        LogTensorDiff("native-vs-cpuRef", nativeTensor, cpuTensor);
        if (cpuSt != 0) Debug.LogWarning($"[CamParity] qi_preprocess_rgb returned {cpuSt}");
        Debug.Log("[CamParity] orientation hint (mean|diff| native vs GPU variants): " +
            $"identity={MeanAbsDiff(nativeTensor, gpuTensor, false, false):F4} flipY={MeanAbsDiff(nativeTensor, gpuTensor, true, false):F4} " +
            $"flipX={MeanAbsDiff(nativeTensor, gpuTensor, false, true):F4} flipXY={MeanAbsDiff(nativeTensor, gpuTensor, true, true):F4}");

        // (4) the same tensors through qinfer (the direct path is idle: no request is pending and none is posted
        //     until the next tick), compared with what the direct run itself produced.
        var oN = new QinferSession.Output();
        var oG = new QinferSession.Output();
        sess.Run(nativeTensor, viewArr, oN);
        sess.Run(gpuTensor, viewArr, oG);
        float side = crop.width;
        Debug.Log($"[CamParity] qinfer: angle direct={directAngle:F2} native-tensor={oN.AngleDegrees:F2} GPU-tensor={oG.AngleDegrees:F2} " +
            $"(|GPU-native|={Mathf.Abs(oG.AngleDegrees - oN.AngleDegrees):F2} deg, |rerun-direct|={Mathf.Abs(oN.AngleDegrees - directAngle):F2} deg)");
        string[] names = { "hinge", "tip", "mid" };
        var sb = new System.Text.StringBuilder("[CamParity] heatmap peaks px diff GPU vs native (max over 3 ch): ");
        for (int c = 0; c < 3; c++)
        {
            ExtractPeakStatic(oN.Heatmaps, c * heatmapSize * heatmapSize, heatmapSize * heatmapSize, heatmapSize, out float nx, out float ny, out float nc);
            ExtractPeakStatic(oG.Heatmaps, c * heatmapSize * heatmapSize, heatmapSize * heatmapSize, heatmapSize, out float gx, out float gy, out float gc);
            float dpx = Mathf.Sqrt((nx - gx) * (nx - gx) + (ny - gy) * (ny - gy)) * side / heatmapSize;
            sb.Append($"{names[c]}={dpx:F2}px(conf {nc:F2}/{gc:F2}) ");
        }
        float kmax = 0f;
        for (int i = 0; i < 6; i++) kmax = Mathf.Max(kmax, Mathf.Abs(oN.Keypoints[i] - oG.Keypoints[i]));
        sb.Append($"| keypoints_norm max diff={kmax * side:F2}px");
        Debug.Log(sb.ToString());
    }

    private float[] RunGpuPreprocess(byte[] rgb, int w, int h, RectInt crop)
    {
        // Texture2D (sRGB RGBA32). Unity textures are BOTTOM-up (row 0 = bottom of the image), and the debug RGB is
        // top-down, so the rows must be flipped on upload to give the texture MRUK's orientation (the shader maps
        // crop.y top-down onto v). The first worn test skipped this flip: the GPU chain then saw an upside-down
        // frame (no confident peaks, native-vs-GPU only matched under "flipY" at ~0.005) -- a test bug, not a native
        // one. With the flip, the "identity" orientation hint should read ~0.005.
        var tex = new Texture2D(w, h, TextureFormat.RGBA32, false, false);
        var rgba = new byte[w * h * 4];
        for (int y = 0; y < h; y++)
        {
            int j = (h - 1 - y) * w * 3, i = y * w * 4;
            for (int x = 0; x < w; x++, i += 4, j += 3)
            {
                rgba[i] = rgb[j]; rgba[i + 1] = rgb[j + 1]; rgba[i + 2] = rgb[j + 2]; rgba[i + 3] = 255;
            }
        }
        tex.LoadRawTextureData(rgba);
        tex.Apply(false);

        // Same RT recipe as CameraFrameProvider.EnsureGPUFrameRT + BlitToFrameRT.
        if (_dirParityRT == null || _dirParityRT.width != w || _dirParityRT.height != h)
        {
            if (_dirParityRT != null) { _dirParityRT.Release(); Destroy(_dirParityRT); }
            _dirParityRT = new RenderTexture(w, h, 0, RenderTextureFormat.ARGB32)
            {
                enableRandomWrite = true,
                useMipMap = true,
                autoGenerateMips = false,
                filterMode = FilterMode.Trilinear,
                wrapMode = TextureWrapMode.Clamp,
                name = "CamDirectParityRT"
            };
            _dirParityRT.Create();
        }
        Graphics.Blit(tex, _dirParityRT);
        _dirParityRT.GenerateMips();
        Destroy(tex);

        ConfigurePreprocessMat(crop, w, h);
        RecreatePreprocessRT();
        preprocessMat.SetFloat("_FlipV", flipPreprocessV ? 1f : 0f);
        Graphics.Blit(_dirParityRT, preprocessRT, preprocessMat);
        if (_inputTensor == null)
            _inputTensor = new Tensor<float>(new TensorShape(1, 3, modelInputSize, modelInputSize));
        TextureConverter.ToTensor(preprocessRT, _inputTensor, new TextureTransform());
        var pr = PendingReadback.Start(_inputTensor);
        pr.WaitForCompletion();
        float[] outData = null;
        if (!pr.CopyTo(ref outData)) throw new InvalidOperationException("parity tensor readback failed");
        return outData;
    }

    private static void LogTensorDiff(string label, float[] a, float[] b)
    {
        const int plane = 192 * 192;
        var sb = new System.Text.StringBuilder($"[CamParity] {label}: ");
        double allMean = 0; float allMax = 0f;
        string[] ch = { "R", "G", "B" };
        for (int c = 0; c < 3; c++)
        {
            double sum = 0; float max = 0f;
            for (int i = 0; i < plane; i++)
            {
                float d = Mathf.Abs(a[c * plane + i] - b[c * plane + i]);
                sum += d; if (d > max) max = d;
            }
            sb.Append($"{ch[c]} mean={sum / plane:F4} max={max:F3}  ");
            allMean += sum / plane; allMax = Mathf.Max(allMax, max);
        }
        sb.Append($"| all mean={allMean / 3:F4} max={allMax:F3} (tensor units; 1/255 = {1f / 255f / 0.22f:F4})");
        Debug.Log(sb.ToString());
    }

    private static double MeanAbsDiff(float[] a, float[] b, bool flipY, bool flipX)
    {
        const int n = 192, plane = n * n;
        double sum = 0;
        for (int c = 0; c < 3; c++)
            for (int y = 0; y < n; y++)
                for (int x = 0; x < n; x++)
                {
                    int by = flipY ? n - 1 - y : y, bx = flipX ? n - 1 - x : x;
                    sum += Mathf.Abs(a[c * plane + y * n + x] - b[c * plane + by * n + bx]);
                }
        return sum / (3 * plane);
    }

    private static string DumpDir()
    {
        string dir = Path.Combine(Application.persistentDataPath, "camdump");
        Directory.CreateDirectory(dir);
        return dir;
    }

    /// <summary>Saves the direct RGB frame (top-down) as PNG: camdump/direct_&lt;ts&gt;.png.</summary>
    private void DumpDirectRgb(byte[] rgb, int w, int h)
    {
        try
        {
            string path = Path.Combine(DumpDir(), $"direct_{DateTime.Now:yyyyMMdd_HHmmss_fff}.png");
            // EncodeArrayToPNG treats buffer row 0 as the image BOTTOM: write the rows reversed.
            var rgba = new byte[w * h * 4];
            for (int y = 0; y < h; y++)
            {
                int src = (h - 1 - y) * w * 3, dst = y * w * 4;
                for (int x = 0; x < w; x++)
                {
                    rgba[dst + x * 4] = rgb[src + x * 3]; rgba[dst + x * 4 + 1] = rgb[src + x * 3 + 1];
                    rgba[dst + x * 4 + 2] = rgb[src + x * 3 + 2]; rgba[dst + x * 4 + 3] = 255;
                }
            }
            WritePngAsync(path, rgba, w, h);
        }
        catch (Exception e) { Debug.LogWarning($"[CamDump] direct dump failed: {e.Message}"); }
    }

    private static void WritePngAsync(string path, byte[] rgbaBottomUp, int w, int h)
    {
        Task.Run(() =>
        {
            try
            {
                byte[] png = ImageConversion.EncodeArrayToPNG(rgbaBottomUp, UnityEngine.Experimental.Rendering.GraphicsFormat.R8G8B8A8_UNorm,
                    (uint)w, (uint)h, 0);
                File.WriteAllBytes(path, png);
                Debug.Log($"[CamDump] saved {path} ({png.Length / 1024} KB, {w}x{h}, top-down)");
            }
            catch (Exception e) { Debug.LogWarning($"[CamDump] PNG write failed: {e.Message}"); }
        });
    }

    // ── Mode 0: colour dump of the MRUK frame ───────────────────
    // Presence of <persistentDataPath>/camdump.txt (checked once per second while frames arrive) saves
    // camdump/mruk_<ts>.png from the frame RT's mip 0, in the same top-down orientation as the direct dump
    // (it uses the same per-session readback-row probe as the real-capture path).

    private float _mrukDumpCheck;
    private bool _mrukDumpBusy;

    private void MaybeDumpMrukFrame(CameraFrameData frame)
    {
        if (frame.FrameTexture == null || _mrukDumpBusy) return;
        float now = Time.realtimeSinceStartup;
        if (now < _mrukDumpCheck) return;
        _mrukDumpCheck = now + 1f;
        try
        {
            string f = Path.Combine(Application.persistentDataPath, "camdump.txt");
            if (!File.Exists(f)) return;
            File.Delete(f);
            bool flipRows = ResolveCaptureFlip(frame.FrameTexture);
            int w = frame.Width, h = frame.Height;
            string path = Path.Combine(DumpDir(), $"mruk_{DateTime.Now:yyyyMMdd_HHmmss_fff}.png");
            _mrukDumpBusy = true;
            AsyncGPUReadback.Request(frame.FrameTexture, 0, TextureFormat.RGBA32, request =>
            {
                _mrukDumpBusy = false;
                if (request.hasError) { Debug.LogWarning("[CamDump] mruk readback failed."); return; }
                var buf = new byte[w * h * 4];
                request.GetData<byte>().CopyTo(buf);
                if (flipRows)
                {
                    int row = w * 4;
                    var tmp = new byte[row];
                    for (int y = 0; y < h / 2; y++)
                    {
                        Buffer.BlockCopy(buf, y * row, tmp, 0, row);
                        Buffer.BlockCopy(buf, (h - 1 - y) * row, buf, y * row, row);
                        Buffer.BlockCopy(tmp, 0, buf, (h - 1 - y) * row, row);
                    }
                }
                for (int i = 3; i < buf.Length; i += 4) buf[i] = 255;
                WritePngAsync(path, buf, w, h);
            });
        }
        catch (Exception e) { _mrukDumpBusy = false; Debug.LogWarning($"[CamDump] mruk dump failed: {e.Message}"); }
    }

    // ── c2r ─────────────────────────────────────────────────────

    // Smoothed latency for the in-headset UI (ModelSwitchUI), exponential over ~20 detections (~1 s).
    /// <summary>Frame timestamp -> result consumed, ms (direct mode: from the sensor; MRUK: from the app's notice).</summary>
    public float UiE2eMs { get; private set; } = float.NaN;
    /// <summary>Camera sensor timestamp -> result consumed on the main thread, ms (both camera paths).</summary>
    public float UiSensorToResultMs { get; private set; } = float.NaN;
    /// <summary>Camera sensor timestamp -> frame reaches the app, ms.</summary>
    public float UiCameraLagMs { get; private set; } = float.NaN;
    /// <summary>Realtime of the last latency sample, to grey out a stale readout.</summary>
    public float UiLatencyUpdatedAt { get; private set; } = -1f;

    private float Smooth(float prev, float x)
    {
        UiLatencyUpdatedAt = Time.realtimeSinceStartup;
        return float.IsNaN(prev) ? x : prev + 0.05f * (x - prev);
    }

    /// <summary>Records capture -> result-consumed latency for the [TrackingPerf] c2r field. Direct mode: the
    /// frame timestamp already is the sensor capture time, so it is the end-to-end figure. MRUK mode: the frame
    /// timestamp is the notice time, so the camera lag measured at notice is added.</summary>
    private void RecordCaptureToResult(float e2eMs)
    {
        if (!float.IsNaN(e2eMs) && e2eMs > 0f) UiE2eMs = Smooth(UiE2eMs, e2eMs);
        float camLag = _pendingFrame.CaptureLagMs;
        if (!float.IsNaN(camLag) && camLag > 0f) UiCameraLagMs = Smooth(UiCameraLagMs, camLag);
        float c2r;
        if (CamDirect.Direct) c2r = e2eMs;
        else
        {
            float lag = _pendingFrame.CaptureLagMs;
            if (float.IsNaN(lag) || lag <= 0f) return;
            c2r = e2eMs + lag;
        }
        if (!float.IsNaN(c2r) && c2r > 0f) UiSensorToResultMs = Smooth(UiSensorToResultMs, c2r);
        _perf.SumC2rMs += c2r;
        _perf.MaxC2rMs = Mathf.Max(_perf.MaxC2rMs, c2r);
        _perf.C2rCount++;
    }
}
