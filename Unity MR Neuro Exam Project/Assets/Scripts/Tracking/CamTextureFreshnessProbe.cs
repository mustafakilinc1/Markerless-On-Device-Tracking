using System;
using System.Collections.Generic;
using System.IO;
using System.Text;
using Meta.XR;
using Unity.Collections;
using UnityEngine;
using UnityEngine.Rendering;
using Debug = UnityEngine.Debug;

/// <summary>
/// Diagnostic: is the pixel content CameraFrameProvider blits at "notice" time the NEW camera frame,
/// or the previous one (Meta documents that Graphics.Blit of PassthroughCameraAccess.GetTexture()
/// "will pick the texture from the previous frame")?
///
/// Active only when &lt;persistentDataPath&gt;/texfresh.txt exists. Self-contained, no edits elsewhere.
///
/// Method: every Unity frame the MRUK texture is copied (own mipped RT) and a ~40x40 signature read back
/// at three points (Update early, LateUpdate late, onBeforeRender), plus once at each provider notice.
/// A signature change between consecutive MRUK samples = a new camera image became visible ("content k").
/// Content k is matched FIFO to the oldest pending provider notice n (the camera frame the provider
/// believes it has). The provider's own blit signature P_n is then compared with content k (fresh) and
/// content k-1 (stale). The sampling point where content k was first seen is histogrammed.
///
/// Log: [TexFresh] every 5 s. See ReportWindow for the format.
/// </summary>
[DefaultExecutionOrder(-32000)]
public class CamTextureFreshnessProbe : MonoBehaviour
{
    private const string FlagFile = "texfresh.txt";
    private const float ChangeEps = 0.02f;      // mean abs diff (0..255) above which two signatures differ
    private const float ReportPeriod = 5f;
    private const int RingSize = 6;
    private const int MaxQueue = 300;

    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
    private static void Boot()
    {
        try
        {
            if (!File.Exists(Path.Combine(Application.persistentDataPath, FlagFile))) return;
        }
        catch { return; }
        var go = new GameObject("CamTextureFreshnessProbe") { hideFlags = HideFlags.HideAndDontSave };
        DontDestroyOnLoad(go);
        var p = go.AddComponent<CamTextureFreshnessProbe>();
        var late = go.AddComponent<CamTextureFreshnessProbeLate>();
        late.Owner = p;
        Debug.Log("[TexFresh] probe active (texfresh.txt found)");
    }

    // ── types ───────────────────────────────────────────────

    private enum Kind { Provider, Mruk }

    private class Sample
    {
        public Kind kind;
        public string label;     // N (at notice), U, L, B
        public int frame;
        public int noticeId;
        public byte[] sig;
        public bool ready, error;
    }

    private class Notice
    {
        public int id, frame;
        public byte[] sig;
    }

    private class Content
    {
        public int id, frame;
        public string label;
        public byte[] sig;
    }

    private class AsyncResult
    {
        public int noticeId, frame;
        public byte[] sig;
        public bool ready, error;
    }

    // ── state ───────────────────────────────────────────────

    private CameraFrameProvider _provider;
    private PassthroughCameraAccess _pca;
    private float _nextFind;
    private bool _beforeRenderHooked;

    private readonly RenderTexture[] _ring = new RenderTexture[RingSize];
    private int _ringIdx;

    private readonly Queue<Sample> _queue = new Queue<Sample>();
    private readonly Queue<Notice> _pending = new Queue<Notice>();
    private readonly Dictionary<int, Content> _contents = new Dictionary<int, Content>();
    private readonly Dictionary<int, int> _noticeContent = new Dictionary<int, int>();   // noticeId -> content id
    private readonly List<AsyncResult> _asyncPending = new List<AsyncResult>();
    private Content _lastContent;
    private byte[] _lastMrukSig;
    private int _nextContentId;
    private int _noticeSeq;
    private Notice _lastProviderNotice;

    // camera interval
    private float _lastNoticeT = -1f;
    private DateTime _lastCapture;

    // window counters
    private int _nNotices, _fresh, _stale, _amb, _other, _unmatched, _orphan, _samples, _errors, _overflow;
    private int _selfN; private double _selfSum;
    private double _noticeIntSum; private int _noticeIntN;
    private double _capIntSum; private int _capIntN;
    private int _aFresh, _aStale1, _aStale2, _aOther, _aAmb, _aUnres;
    private readonly SortedDictionary<string, int> _firstSeen = new SortedDictionary<string, int>(StringComparer.Ordinal);
    // cumulative
    private int _cFresh, _cStale, _cAmb, _cOther;
    private float _windowStart;
    private float _lastAsyncRequestT = -10f;

    // ── lifecycle ───────────────────────────────────────────

    private void OnDestroy()
    {
        if (_provider != null) _provider.OnNewFrame -= OnFrame;
        if (_beforeRenderHooked) Application.onBeforeRender -= OnBeforeRender;
        for (int i = 0; i < RingSize; i++)
            if (_ring[i] != null) { _ring[i].Release(); Destroy(_ring[i]); _ring[i] = null; }
    }

    private bool EnsureRefs()
    {
        if (_provider == null || _pca == null)
        {
            if (Time.realtimeSinceStartup < _nextFind) return false;
            _nextFind = Time.realtimeSinceStartup + 1f;
            if (_provider == null)
            {
                _provider = FindFirstObjectByType<CameraFrameProvider>();
                if (_provider != null) _provider.OnNewFrame += OnFrame;
            }
            if (_pca == null) _pca = FindFirstObjectByType<PassthroughCameraAccess>();
            if (!_beforeRenderHooked) { Application.onBeforeRender += OnBeforeRender; _beforeRenderHooked = true; }
            if (_windowStart <= 0f) _windowStart = Time.realtimeSinceStartup;
        }
        return _provider != null && _pca != null;
    }

    private bool PcaReady => _pca != null && _pca.enabled && _pca.IsPlaying;

    private void Update()
    {
        if (!EnsureRefs()) return;
        if (PcaReady) SampleMruk("U", 0);
        Drain();
        ResolveAsync();
        MaybeReport();
    }

    internal void LateTick()
    {
        if (_provider == null || _pca == null) return;
        if (PcaReady) SampleMruk("L", 0);
        Drain();
    }

    private void OnBeforeRender()
    {
        if (_provider == null || _pca == null) return;
        if (PcaReady) SampleMruk("B", 0);
    }

    // ── provider event ──────────────────────────────────────

    private void OnFrame(CameraFrameData d)
    {
        if (d.FrameTexture == null || !PcaReady) return;
        _noticeSeq++;
        _nNotices++;

        float t = Time.realtimeSinceStartup;
        if (_lastNoticeT > 0f) { _noticeIntSum += (t - _lastNoticeT) * 1000.0; _noticeIntN++; }
        _lastNoticeT = t;
        var cap = _pca.Timestamp;
        if (_lastCapture != default && cap != default)
        {
            double ms = (cap - _lastCapture).TotalMilliseconds;
            if (ms > 0 && ms < 500) { _capIntSum += ms; _capIntN++; }
        }
        _lastCapture = cap;

        // 1) the provider's own blit result (already blitted + mips generated by the provider)
        var ps = Enq(Kind.Provider, "P", _noticeSeq);
        var rt = d.FrameTexture;
        int mip = Mathf.Min(MipFor(rt.width, rt.height), Mathf.Max(0, rt.mipmapCount - 1));
        AsyncGPUReadback.Request(rt, mip, req => OnReadback(req, ps));

        // 2) MRUK texture right now (same command-stream position as the provider's blit)
        SampleMruk("N", _noticeSeq);

        // 3) Meta's recommended route, once per second
        if (t - _lastAsyncRequestT >= 1f)
        {
            _lastAsyncRequestT = t;
            var tex = _pca.GetTexture();
            if (tex != null)
            {
                var ar = new AsyncResult { noticeId = _noticeSeq, frame = Time.frameCount };
                _asyncPending.Add(ar);
                int L = MipFor(tex.width, tex.height);
                AsyncGPUReadback.Request(tex, 0, req => OnFullReadback(req, ar, L));
            }
        }
    }

    // ── sampling ────────────────────────────────────────────

    private Sample Enq(Kind k, string label, int noticeId)
    {
        var s = new Sample { kind = k, label = label, frame = Time.frameCount, noticeId = noticeId };
        _queue.Enqueue(s);
        _samples++;
        return s;
    }

    private void SampleMruk(string label, int noticeId)
    {
        var tex = _pca.GetTexture();
        if (tex == null) return;
        int w = tex.width, h = tex.height;
        _ringIdx = (_ringIdx + 1) % RingSize;
        var rt = _ring[_ringIdx];
        if (rt == null || rt.width != w || rt.height != h)
        {
            if (rt != null) { rt.Release(); Destroy(rt); }
            // Same descriptor as CameraFrameProvider's frame RT so mip generation matches.
            rt = new RenderTexture(w, h, 0, RenderTextureFormat.ARGB32)
            {
                enableRandomWrite = true,
                useMipMap = true,
                autoGenerateMips = false,
                filterMode = FilterMode.Trilinear,
                wrapMode = TextureWrapMode.Clamp,
                name = "TexFreshCopy" + _ringIdx
            };
            rt.Create();
            _ring[_ringIdx] = rt;
        }
        Graphics.Blit(tex, rt);
        rt.GenerateMips();
        var s = Enq(Kind.Mruk, label, noticeId);
        int mip = Mathf.Min(MipFor(w, h), Mathf.Max(0, rt.mipmapCount - 1));
        AsyncGPUReadback.Request(rt, mip, req => OnReadback(req, s));
    }

    private static int MipFor(int w, int h)
    {
        int m = Mathf.Max(w, h);
        return Mathf.Max(0, Mathf.RoundToInt(Mathf.Log(Mathf.Max(1f, m / 40f), 2f)));
    }

    private static void OnReadback(AsyncGPUReadbackRequest req, Sample s)
    {
        if (req.hasError || req.width <= 0 || req.height <= 0) { s.error = true; s.ready = true; return; }
        var data = req.GetData<byte>();
        int n = req.width * req.height;
        if (data.Length < n) { s.error = true; s.ready = true; return; }
        int bpp = data.Length / n;
        int ch = bpp >= 2 ? 1 : 0;   // green
        var sig = new byte[n];
        for (int i = 0; i < n; i++) sig[i] = data[i * bpp + ch];
        s.sig = sig;
        s.ready = true;
    }

    private static void OnFullReadback(AsyncGPUReadbackRequest req, AsyncResult r, int mipL)
    {
        if (req.hasError || req.width <= 0 || req.height <= 0) { r.error = true; r.ready = true; return; }
        var data = req.GetData<byte>();
        int w = req.width, h = req.height;
        long n = (long)w * h;
        if (data.Length < n) { r.error = true; r.ready = true; return; }
        int bpp = (int)(data.Length / n);
        int ch = bpp >= 2 ? 1 : 0;
        int gw = Mathf.Max(1, w >> mipL), gh = Mathf.Max(1, h >> mipL);
        var sig = new byte[gw * gh];
        for (int cy = 0; cy < gh; cy++)
        {
            int y0 = (int)((long)cy * h / gh), y1 = (int)((long)(cy + 1) * h / gh);
            int sy = Mathf.Max(1, (y1 - y0) / 8);
            for (int cx = 0; cx < gw; cx++)
            {
                int x0 = (int)((long)cx * w / gw), x1 = (int)((long)(cx + 1) * w / gw);
                int sx = Mathf.Max(1, (x1 - x0) / 8);
                int sum = 0, cnt = 0;
                for (int y = y0; y < y1; y += sy)
                    for (int x = x0; x < x1; x += sx)
                    {
                        sum += data[(int)(((long)y * w + x) * bpp + ch)];
                        cnt++;
                    }
                sig[cy * gw + cx] = (byte)(cnt > 0 ? (sum + cnt / 2) / cnt : 0);
            }
        }
        r.sig = sig;
        r.ready = true;
    }

    // ── analysis ────────────────────────────────────────────

    private static float Dist(byte[] a, byte[] b)
    {
        if (a == null || b == null || a.Length != b.Length || a.Length == 0) return float.MaxValue;
        long s = 0;
        for (int i = 0; i < a.Length; i++) s += Math.Abs(a[i] - b[i]);
        return (float)s / a.Length;
    }

    /// <summary>Distance that tolerates a vertical flip between readback conventions.</summary>
    private static float DistFlipTolerant(byte[] a, byte[] b, int gw)
    {
        float d = Dist(a, b);
        if (a == null || b == null || a.Length != b.Length || gw <= 0 || a.Length % gw != 0) return d;
        int gh = a.Length / gw;
        long s = 0;
        for (int y = 0; y < gh; y++)
        {
            int ya = y * gw, yb = (gh - 1 - y) * gw;
            for (int x = 0; x < gw; x++) s += Math.Abs(a[ya + x] - b[yb + x]);
        }
        return Mathf.Min(d, (float)s / a.Length);
    }

    private void Drain()
    {
        if (_queue.Count > MaxQueue)
        {
            _queue.Clear(); _pending.Clear(); _lastMrukSig = null; _lastContent = null;
            _overflow++;
            return;
        }
        while (_queue.Count > 0 && _queue.Peek().ready)
        {
            var s = _queue.Dequeue();
            if (s.error) { _errors++; continue; }
            if (s.kind == Kind.Provider)
            {
                var n = new Notice { id = s.noticeId, frame = s.frame, sig = s.sig };
                _pending.Enqueue(n);
                _lastProviderNotice = n;
            }
            else
            {
                ProcessMruk(s);
            }
        }
    }

    private void ProcessMruk(Sample s)
    {
        if (s.label == "N" && _lastProviderNotice != null && _lastProviderNotice.id == s.noticeId)
        {
            float sd = Dist(_lastProviderNotice.sig, s.sig);
            if (sd < float.MaxValue) { _selfSum += sd; _selfN++; }
        }

        if (_lastMrukSig == null)
        {
            _lastMrukSig = s.sig;
            _lastContent = new Content { id = _nextContentId++, frame = s.frame, label = s.label, sig = s.sig };
            _contents[_lastContent.id] = _lastContent;
            return;
        }
        if (Dist(s.sig, _lastMrukSig) <= ChangeEps) return;   // same camera image as before

        var prev = _lastContent;
        var c = new Content { id = _nextContentId++, frame = s.frame, label = s.label, sig = s.sig };
        _contents[c.id] = c;
        _contents.Remove(c.id - 16);
        _lastContent = c;
        _lastMrukSig = s.sig;

        // Drop notices whose image never showed up (older than 3 frames).
        while (_pending.Count > 0 && s.frame - _pending.Peek().frame > 3) { _pending.Dequeue(); _unmatched++; }
        if (_pending.Count == 0 || _pending.Peek().frame > s.frame) { _orphan++; return; }

        var n = _pending.Dequeue();
        _noticeContent[n.id] = c.id;
        string key = "+" + (s.frame - n.frame) + s.label;
        _firstSeen.TryGetValue(key, out int kc);
        _firstSeen[key] = kc + 1;

        float sep = Dist(c.sig, prev.sig);
        float dF = Dist(n.sig, c.sig);
        float dS = Dist(n.sig, prev.sig);
        if (dF <= 0.3f * sep && dF < dS) { _fresh++; _cFresh++; }
        else if (dS <= 0.3f * sep && dS < dF) { _stale++; _cStale++; }
        else if (Mathf.Min(dF, dS) > 0.8f * sep) { _other++; _cOther++; }
        else { _amb++; _cAmb++; }
    }

    private void ResolveAsync()
    {
        for (int i = _asyncPending.Count - 1; i >= 0; i--)
        {
            var r = _asyncPending[i];
            if (!r.ready) { if (Time.frameCount - r.frame > 120) { _asyncPending.RemoveAt(i); _aUnres++; } continue; }
            if (r.error) { _asyncPending.RemoveAt(i); _aUnres++; continue; }
            int age = Time.frameCount - r.frame;
            if (age < 5) continue;   // let following contents appear
            if (!_noticeContent.TryGetValue(r.noticeId, out int k))
            {
                if (age > 20) { _asyncPending.RemoveAt(i); _aUnres++; }
                continue;
            }
            _asyncPending.RemoveAt(i);

            // candidate offsets relative to the notice's content: +1, 0, -1, -2
            float[] d = new float[4];
            int gw = 0;
            for (int o = 0; o < 4; o++)
            {
                int id = k + 1 - o;
                d[o] = float.MaxValue;
                if (_contents.TryGetValue(id, out var c))
                {
                    gw = GridWidth(c.sig.Length);
                    d[o] = DistFlipTolerant(r.sig, c.sig, gw);
                }
            }
            int best = 0; float bd = d[0], second = float.MaxValue;
            for (int o = 1; o < 4; o++) if (d[o] < bd) { bd = d[o]; best = o; }
            for (int o = 0; o < 4; o++) if (o != best && d[o] < second) second = d[o];
            if (bd == float.MaxValue) { _aUnres++; continue; }
            if (second < float.MaxValue && bd > 0.5f * second) { _aAmb++; continue; }
            switch (best)
            {
                case 1: _aFresh++; break;     // offset 0: same camera frame as the notice
                case 2: _aStale1++; break;    // offset -1
                case 3: _aStale2++; break;    // offset -2
                default: _aOther++; break;    // +1: newer than the notice's frame
            }
        }
    }

    private static int GridWidth(int len)
    {
        // Mip grids are ~square-ish (40x40 for 1280x1280). Recover width assuming square; flip test is
        // harmless if wrong (falls back to plain distance via the modulo check).
        int g = Mathf.RoundToInt(Mathf.Sqrt(len));
        return g * g == len ? g : 0;
    }

    // ── reporting ───────────────────────────────────────────

    private void MaybeReport()
    {
        float now = Time.realtimeSinceStartup;
        if (_windowStart <= 0f) { _windowStart = now; return; }
        if (now - _windowStart < ReportPeriod) return;
        float span = now - _windowStart;

        var sb = new StringBuilder(384);
        sb.Append("[TexFresh] ").Append(span.ToString("F1")).Append("s notices=").Append(_nNotices);
        sb.Append(" interval(ms) notice=").Append(_noticeIntN > 0 ? (_noticeIntSum / _noticeIntN).ToString("F1") : "n/a");
        sb.Append(" capture=").Append(_capIntN > 0 ? (_capIntSum / _capIntN).ToString("F1") : "n/a");
        sb.Append(" | providerBlit fresh=").Append(_fresh).Append(" stale=").Append(_stale)
          .Append(" ambiguous=").Append(_amb).Append(" other=").Append(_other)
          .Append(" unmatched=").Append(_unmatched).Append(" orphanChange=").Append(_orphan);
        int ct = _cFresh + _cStale + _cAmb + _cOther;
        sb.Append(" (cum ").Append(_cFresh).Append('/').Append(_cStale).Append('/').Append(_cAmb).Append('/').Append(_cOther)
          .Append(" f/s/a/o, stale% of decided=")
          .Append(_cFresh + _cStale > 0 ? (100f * _cStale / (_cFresh + _cStale)).ToString("F0") : "n/a").Append(')');
        sb.Append(" | firstSeen{");
        bool first = true;
        foreach (var kv in _firstSeen)
        {
            if (!first) sb.Append(' ');
            sb.Append(kv.Key).Append('=').Append(kv.Value);
            first = false;
        }
        sb.Append("} | asyncReadback sameFrame=").Append(_aFresh).Append(" prev1=").Append(_aStale1)
          .Append(" prev2=").Append(_aStale2).Append(" newer=").Append(_aOther)
          .Append(" ambiguous=").Append(_aAmb).Append(" unresolved=").Append(_aUnres);
        sb.Append(" | selfDist(blit vs N-sample) avg=").Append(_selfN > 0 ? (_selfSum / _selfN).ToString("F3") : "n/a");
        sb.Append(" samples=").Append(_samples).Append(" err=").Append(_errors).Append(" overflow=").Append(_overflow);
        Debug.Log(sb.ToString());

        _nNotices = _fresh = _stale = _amb = _other = _unmatched = _orphan = _samples = _errors = 0;
        _selfN = 0; _selfSum = 0;
        _noticeIntSum = 0; _noticeIntN = 0; _capIntSum = 0; _capIntN = 0;
        _aFresh = _aStale1 = _aStale2 = _aOther = _aAmb = _aUnres = 0;
        _firstSeen.Clear();
        _windowStart = now;
        // keep noticeContent bounded
        if (_noticeContent.Count > 400) _noticeContent.Clear();
    }
}

/// <summary>Runs LateUpdate after every other script so the "late" sample is as late as scripts allow.</summary>
[DefaultExecutionOrder(32000)]
public class CamTextureFreshnessProbeLate : MonoBehaviour
{
    internal CamTextureFreshnessProbe Owner;
    private void LateUpdate() { if (Owner != null) Owner.LateTick(); }
}
