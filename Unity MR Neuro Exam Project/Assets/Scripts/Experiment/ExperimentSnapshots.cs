using System;
using System.Collections.Generic;
using System.IO;
using System.Text;
using System.Threading.Tasks;
using Tracking;
using Unity.Collections;
using UnityEngine;
using UnityEngine.Rendering;

namespace Experiment
{
    /// <summary>
    /// JPEG snapshots and periodic frame dumps of the camera frames the detector sees. Frames are
    /// blitted to a small RT on the main thread, read back asynchronously, and encoded and written on
    /// a worker thread. Output: experiment_snapshots/ and experiment_frames/ (+ frames.csv) in the session dir.
    /// </summary>
    public sealed class ExperimentSnapshots : MonoBehaviour
    {
        /// <summary>Flip the blit vertically. AsyncGPUReadback rows are bottom-up and EncodeArrayToJPG treats
        /// row 0 as the bottom, so an upright Unity texture needs no flip; set if the camera texture is flipped in UV.</summary>
        public static bool FlipY = false;
        private const int JpegQuality = 85;
        private const int MaxInFlight = 3;

        private CameraFrameProvider _camera;
        private double _nextFind;
        private readonly Queue<(BridgeRequest req, int maxWidth, double deadline)> _snapshots =
            new Queue<(BridgeRequest, int, double)>();
        private int _dumpEveryN, _dumpMaxWidth = 640, _frameCounter, _inFlight, _snapSeq, _dumpSeq;
        private readonly object _csvLock = new object();

        public int DumpEveryN => _dumpEveryN;

        public void SetDump(int everyN, int maxWidth)
        {
            _dumpEveryN = Mathf.Max(0, everyN);
            _dumpMaxWidth = maxWidth > 0 ? maxWidth : 640;
            _frameCounter = 0;
        }

        public void RequestSnapshot(BridgeRequest req, int maxWidth)
        {
            _snapshots.Enqueue((req, maxWidth > 0 ? maxWidth : 640, Time.realtimeSinceStartupAsDouble + 14.0));
            _requestedAt = Time.realtimeSinceStartupAsDouble;
        }

        private void Update()
        {
            double now = Time.realtimeSinceStartupAsDouble;
            if (_camera == null && now >= _nextFind)
            {
                _nextFind = now + 1.0;
                _camera = FindFirstObjectByType<CameraFrameProvider>();
                if (_camera != null) _camera.OnNewFrame += OnFrame;
            }
            if (_snapshots.Count > 0) ServiceCamdump(now); else _camdumpWritten = -1;
            while (_snapshots.Count > 0 && _snapshots.Peek().deadline < now)
                _snapshots.Dequeue().req.Fail("no camera frame arrived within 14 s (camera not streaming, or direct camera mode that bypasses OnNewFrame)");
        }

        // ── Direct camera mode (3): OnNewFrame never fires. The detector writes a full-frame RGB PNG into
        // persistentDataPath/camdump when camdump.txt appears; use that as the snapshot.
        private double _requestedAt, _lastFrameRealtime = -1, _camdumpWritten = -1;
        private HashSet<string> _camdumpBefore;

        private void ServiceCamdump(double now)
        {
            if (_lastFrameRealtime > 0 && now - _lastFrameRealtime < 2.0) return; // normal OnFrame path works
            if (now - _requestedAt < 1.5 && _camdumpWritten < 0) return;
            try
            {
                string dumpDir = Path.Combine(Application.persistentDataPath, "camdump");
                if (_camdumpWritten < 0)
                {
                    Directory.CreateDirectory(dumpDir);
                    _camdumpBefore = new HashSet<string>(Directory.GetFiles(dumpDir, "direct_*.png"));
                    File.WriteAllText(Path.Combine(Application.persistentDataPath, "camdump.txt"), "1");
                    _camdumpWritten = now;
                    return;
                }
                foreach (string f in Directory.GetFiles(dumpDir, "direct_*.png"))
                {
                    if (_camdumpBefore.Contains(f)) continue;
                    long len1 = new FileInfo(f).Length;
                    if (len1 == 0 || (DateTime.UtcNow - File.GetLastWriteTimeUtc(f)).TotalMilliseconds < 500) continue;
                    byte[] bytes;
                    try { bytes = File.ReadAllBytes(f); } catch { continue; }
                    string dir = EnsureDir("experiment_snapshots");
                    if (dir == null) { _snapshots.Dequeue().req.Fail("no session directory"); return; }
                    var item = _snapshots.Dequeue();
                    double rt = Time.realtimeSinceStartupAsDouble;
                    string dest = Path.Combine(dir, $"snap_{_snapSeq++:D4}_{rt:F3}.png");
                    File.WriteAllBytes(dest, bytes);
                    _camdumpWritten = -1;
                    item.req.Ok(new Dictionary<string, object>
                    {
                        ["path"] = dest, ["capture_utc"] = ExperimentClock.UtcNsToIso(ExperimentClock.RealtimeToUtcNs(rt)),
                        ["realtime_s"] = rt, ["source"] = "camdump_direct", ["note"] = "capture time is approximate (within ~1 s)",
                    });
                    return;
                }
            }
            catch (Exception e) { Debug.LogWarning("[ExperimentSnapshots] camdump: " + e.Message); }
        }

        private void OnDestroy()
        {
            if (_camera != null) _camera.OnNewFrame -= OnFrame;
        }

        private void OnFrame(CameraFrameData frame)
        {
            if (frame.FrameTexture == null) return;
            _lastFrameRealtime = Time.realtimeSinceStartupAsDouble;
            bool dumpDue = false;
            if (_dumpEveryN > 0) dumpDue = ++_frameCounter >= _dumpEveryN;
            if (dumpDue) _frameCounter = 0;

            double captureRealtime = frame.Timestamp - (float.IsFinite(frame.CaptureLagMs) ? frame.CaptureLagMs : 0f) / 1000.0;
            string captureUtc = ExperimentClock.UtcNsToIso(ExperimentClock.RealtimeToUtcNs(captureRealtime));

            while (_snapshots.Count > 0)
            {
                var item = _snapshots.Dequeue();
                string dir = EnsureDir("experiment_snapshots");
                if (dir == null) { item.req.Fail("no session directory"); continue; }
                string file = Path.Combine(dir, $"snap_{_snapSeq++:D4}_{frame.Timestamp:F3}.jpg");
                BridgeRequest req = item.req;
                Capture(frame, item.maxWidth, file, () =>
                {
                    req.Ok(new Dictionary<string, object>
                    {
                        ["path"] = file, ["capture_utc"] = captureUtc, ["realtime_s"] = (double)frame.Timestamp,
                    });
                }, err => req.Fail(err));
            }

            if (dumpDue && _inFlight < MaxInFlight)
            {
                string dir = EnsureDir("experiment_frames");
                if (dir != null)
                {
                    string name = $"f_{_dumpSeq++:D6}.jpg";
                    string csv = Path.Combine(dir, "frames.csv");
                    double rt = frame.Timestamp;
                    Capture(frame, _dumpMaxWidth, Path.Combine(dir, name), () =>
                    {
                        lock (_csvLock)
                        {
                            bool header = !File.Exists(csv);
                            File.AppendAllText(csv, (header ? "file,realtime_s,capture_utc\n" : "") +
                                $"{name},{rt.ToString("R", System.Globalization.CultureInfo.InvariantCulture)},{captureUtc}\n");
                        }
                    }, null);
                }
            }
        }

        private static string EnsureDir(string sub)
        {
            string root = HeadsetSessionLog.SessionDir;
            if (string.IsNullOrEmpty(root)) return null;
            string dir = Path.Combine(root, sub);
            Directory.CreateDirectory(dir);
            return dir;
        }

        private void Capture(CameraFrameData frame, int maxWidth, string path, Action onWritten, Action<string> onError)
        {
            int w = Mathf.Min(maxWidth, frame.Width), h = Mathf.Max(1, Mathf.RoundToInt(w * (float)frame.Height / frame.Width));
            var rt = RenderTexture.GetTemporary(w, h, 0, RenderTextureFormat.ARGB32);
            if (FlipY) Graphics.Blit(frame.FrameTexture, rt, new Vector2(1, -1), new Vector2(0, 1));
            else Graphics.Blit(frame.FrameTexture, rt);
            _inFlight++;
            AsyncGPUReadback.Request(rt, 0, TextureFormat.RGBA32, req =>
            {
                _inFlight--;
                RenderTexture.ReleaseTemporary(rt);
                if (req.hasError) { onError?.Invoke("GPU readback failed"); return; }
                byte[] pixels = req.GetData<byte>().ToArray();
                Task.Run(() =>
                {
                    try
                    {
                        byte[] jpg = ImageConversion.EncodeArrayToJPG(pixels, UnityEngine.Experimental.Rendering.GraphicsFormat.R8G8B8A8_UNorm,
                            (uint)w, (uint)h, 0, JpegQuality);
                        File.WriteAllBytes(path, jpg);
                        onWritten?.Invoke();
                    }
                    catch (Exception e)
                    {
                        onError?.Invoke("encode/write failed: " + e.Message);
                    }
                });
            });
        }
    }
}
