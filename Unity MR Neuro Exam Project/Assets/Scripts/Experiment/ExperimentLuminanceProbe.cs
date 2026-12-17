using System.Globalization;
using Tracking;
using Unity.Collections;
using UnityEngine;
using UnityEngine.Rendering;

namespace Experiment
{
    /// <summary>
    /// Mean luma (0..255) of each camera frame, overall and over the centre half, from a 64x64 downsample
    /// read back asynchronously. Writes experiment_luma.csv:
    /// capture_utc,receive_realtime_s,capture_lag_ms,luma_mean,luma_center. Used to see the PC's black/white
    /// sync bursts and to confirm the screen is in view. Never blocks the main thread.
    /// </summary>
    public sealed class ExperimentLuminanceProbe : MonoBehaviour
    {
        private const int Size = 64;
        private const int MaxInFlight = 4;

        public bool Enabled { get; set; }
        public float LastMean { get; private set; } = float.NaN;
        public float LastCenter { get; private set; } = float.NaN;

        private CameraFrameProvider _camera;
        private double _nextFind;
        private int _inFlight;

        private void Update()
        {
            double now = Time.realtimeSinceStartupAsDouble;
            if (_camera == null && now >= _nextFind)
            {
                _nextFind = now + 1.0;
                _camera = FindFirstObjectByType<CameraFrameProvider>();
                if (_camera != null) _camera.OnNewFrame += OnFrame;
            }
        }

        private void OnDestroy()
        {
            if (_camera != null) _camera.OnNewFrame -= OnFrame;
        }

        private void OnFrame(CameraFrameData frame)
        {
            if (!Enabled || frame.FrameTexture == null || _inFlight >= MaxInFlight) return;
            double receive = frame.Timestamp;
            float lag = frame.CaptureLagMs;
            double captureRealtime = receive - (float.IsFinite(lag) ? lag : 0f) / 1000.0;
            string captureUtc = ExperimentClock.UtcNsToIso(ExperimentClock.RealtimeToUtcNs(captureRealtime));

            var rt = RenderTexture.GetTemporary(Size, Size, 0, RenderTextureFormat.ARGB32);
            Graphics.Blit(frame.FrameTexture, rt);
            _inFlight++;
            AsyncGPUReadback.Request(rt, 0, TextureFormat.RGBA32, req =>
            {
                _inFlight--;
                RenderTexture.ReleaseTemporary(rt);
                if (req.hasError) return;
                NativeArray<byte> data = req.GetData<byte>();
                double sumAll = 0, sumCenter = 0;
                int nCenter = 0;
                for (int y = 0; y < Size; y++)
                    for (int x = 0; x < Size; x++)
                    {
                        int i = (y * Size + x) * 4;
                        float l = 0.299f * data[i] + 0.587f * data[i + 1] + 0.114f * data[i + 2];
                        sumAll += l;
                        if (x >= Size / 4 && x < 3 * Size / 4 && y >= Size / 4 && y < 3 * Size / 4) { sumCenter += l; nCenter++; }
                    }
                LastMean = (float)(sumAll / (Size * Size));
                LastCenter = (float)(sumCenter / nCenter);
                HeadsetSessionLog.Record("experiment_luma.csv",
                    "capture_utc,receive_realtime_s,capture_lag_ms,luma_mean,luma_center",
                    captureUtc, receive, float.IsFinite(lag) ? lag : 0f, LastMean, LastCenter);
            });
        }
    }
}
