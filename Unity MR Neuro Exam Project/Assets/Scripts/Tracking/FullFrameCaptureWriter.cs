using System;
using System.Collections.Concurrent;
using System.IO;
using System.Threading;
using UnityEngine;
using UnityEngine.Experimental.Rendering;

namespace Tracking
{
    /// <summary>
    /// Encodes and writes full-resolution capture frames off the main thread.
    ///
    /// At 10 Hz a 1280x960 JPEG encode costs far too much main-thread time for a 72 Hz
    /// MR app, so encoding runs on a dedicated worker fed by a bounded queue. The bound
    /// is the safety valve: if the worker cannot keep up, frames are dropped and counted
    /// rather than growing an unbounded backlog until the app is killed for memory.
    ///
    /// Frames are also byte-budgeted. At 10 Hz with no motion gate this writes roughly
    /// 2.5-3.5 GB/hour, so an unattended session will fill the headset without a cap.
    /// </summary>
    public class FullFrameCaptureWriter : IDisposable
    {
        private struct Job
        {
            public byte[] Rgba;          // pooled; returned to the pool after encoding
            public int Width, Height;
            public string ImagePath;
            public string LabelPath;     // null when the frame is unlabeled
            public string LabelJson;
            public bool FlipVertically;
            public string QaPath;        // null when no QA overlay was requested
            public QaOverlayInfo Qa;
        }

        /// <summary>
        /// Everything a QA overlay draws. Passed by value so the worker never touches
        /// live tracking state.
        /// </summary>
        public struct QaOverlayInfo
        {
            public int TipX, TipY, MidX, MidY, HingeX, HingeY;
            public bool TipProjected, MidProjected, HingeProjected;
            public bool TipVisible, MidVisible, HingeVisible;
            public int CropX, CropY, CropW, CropH;
            public bool CropWasFallback;
            public bool Labeled;
            public bool AlignmentConfirmed;
            public bool HingeFresh;
            public bool PriorsValid;
            public float HingeAngleDeg;
            public float HingeAngleRaw;
            public float HingeAgeSeconds;
            public float HingeRangeMin, HingeRangeMax;
            public int FrameIndex;
            public int TrustFlags;
        }

        private readonly BlockingCollection<Job> _queue;
        private readonly ConcurrentBag<byte[]> _bufferPool = new ConcurrentBag<byte[]>();
        private readonly Thread _worker;
        private readonly int _jpegQuality;
        private readonly long _maxBytes;
        private volatile bool _running = true;

        // Counters are read from the main thread for the HUD, written by the worker.
        private long _bytesWritten;
        private int _saved;
        private int _dropped;
        private int _failed;
        private volatile bool _budgetExhausted;

        public long BytesWritten => Interlocked.Read(ref _bytesWritten);
        public int Saved => _saved;
        public int Dropped => _dropped;
        public int Failed => _failed;
        public bool BudgetExhausted => _budgetExhausted;
        public int QueueDepth => _queue.Count;

        public FullFrameCaptureWriter(int jpegQuality, int queueDepth, long maxBytes)
        {
            _jpegQuality = Mathf.Clamp(jpegQuality, 1, 100);
            _maxBytes = maxBytes;
            _queue = new BlockingCollection<Job>(Mathf.Max(1, queueDepth));

            _worker = new Thread(WorkerLoop)
            {
                IsBackground = true,
                Name = "FullFrameCaptureWriter",
                Priority = System.Threading.ThreadPriority.BelowNormal,
            };
            _worker.Start();
        }

        /// <summary>
        /// Rents a scratch buffer sized for one frame. Reused across captures because at
        /// 10 Hz a fresh 4.9 MB allocation per frame is significant GC pressure.
        /// </summary>
        public byte[] RentBuffer(int byteCount)
        {
            while (_bufferPool.TryTake(out var buf))
            {
                if (buf.Length >= byteCount) return buf;
                // Undersized (resolution changed) — drop it and try the next.
            }
            return new byte[byteCount];
        }

        /// <summary>
        /// Queues a frame for encoding. Returns false when the queue is full or the byte
        /// budget is spent — the caller should return the buffer and count a drop.
        /// </summary>
        public bool TryEnqueue(byte[] rgba, int width, int height, string imagePath,
            string labelPath, string labelJson, bool flipVertically,
            string qaPath = null, QaOverlayInfo qa = default)
        {
            if (!_running || _budgetExhausted)
                return false;

            var job = new Job
            {
                Rgba = rgba,
                Width = width,
                Height = height,
                ImagePath = imagePath,
                LabelPath = labelPath,
                LabelJson = labelJson,
                FlipVertically = flipVertically,
                QaPath = qaPath,
                Qa = qa,
            };

            if (_queue.TryAdd(job)) return true;

            Interlocked.Increment(ref _dropped);
            return false;
        }

        public void ReturnBuffer(byte[] buf)
        {
            if (buf != null) _bufferPool.Add(buf);
        }

        private void WorkerLoop()
        {
            // Runs until Dispose() completes adding and the queue is empty, so frames already
            // queued at shutdown are still written rather than dropped.
            foreach (var job in _queue.GetConsumingEnumerable())
            {
                try
                {
                    if (job.FlipVertically)
                        FlipRowsInPlace(job.Rgba, job.Width, job.Height, 4);

                    // EncodeArrayToJPG takes a raw byte array rather than a Texture2D, so
                    // it does not touch the Unity object graph and is safe here. If a
                    // future Unity version disagrees it throws, and the catch below turns
                    // it into a counted failure rather than a silent stall.
                    byte[] jpg = ImageConversion.EncodeArrayToJPG(
                        job.Rgba, GraphicsFormat.R8G8B8A8_UNorm,
                        (uint)job.Width, (uint)job.Height, 0, _jpegQuality);

                    if (jpg == null || jpg.Length == 0)
                    {
                        Interlocked.Increment(ref _failed);
                        continue;
                    }

                    File.WriteAllBytes(job.ImagePath, jpg);

                    if (!string.IsNullOrEmpty(job.LabelPath) && job.LabelJson != null)
                        File.WriteAllText(job.LabelPath, job.LabelJson);

                    long total = Interlocked.Add(ref _bytesWritten, jpg.Length);
                    Interlocked.Increment(ref _saved);

                    // Drawn AFTER the training image is encoded, so the overlay never
                    // contaminates the data — it mutates the buffer we are about to
                    // recycle anyway.
                    //
                    // The buffer is in encoder order (row 0 = image BOTTOM) while the overlay
                    // and the labels are top-down, so it is drawn on a top-down view. Drawing
                    // straight into the encoder-order buffer put every marker at H-1-y: the
                    // markers then landed on the arm exactly when the training image was
                    // upside-down against its labels, hiding the flip they exist to catch.
                    if (!string.IsNullOrEmpty(job.QaPath))
                    {
                        FlipRowsInPlace(job.Rgba, job.Width, job.Height, 4);
                        DrawQaOverlay(job.Rgba, job.Width, job.Height, job.Qa);
                        FlipRowsInPlace(job.Rgba, job.Width, job.Height, 4);
                        byte[] qaJpg = ImageConversion.EncodeArrayToJPG(
                            job.Rgba, GraphicsFormat.R8G8B8A8_UNorm,
                            (uint)job.Width, (uint)job.Height, 0, 80);
                        if (qaJpg != null && qaJpg.Length > 0)
                        {
                            File.WriteAllBytes(job.QaPath, qaJpg);
                            total = Interlocked.Add(ref _bytesWritten, qaJpg.Length);
                        }
                    }

                    if (_maxBytes > 0 && total >= _maxBytes && !_budgetExhausted)
                    {
                        _budgetExhausted = true;
                        Debug.LogWarning($"[FullFrameCaptureWriter] Byte budget reached " +
                            $"({total / (1024f * 1024f * 1024f):F2} GB) — capture stopped. " +
                            "Pull the data off the device or raise captureMaxBytes.");
                    }
                }
                catch (Exception e)
                {
                    Interlocked.Increment(ref _failed);
                    // Throttled: a systemic failure (permissions, full disk) would
                    // otherwise emit one log line per frame at 10 Hz.
                    if (_failed == 1 || _failed % 50 == 0)
                        Debug.LogError($"[FullFrameCaptureWriter] Write failed (#{_failed}): {e.Message}");
                }
                finally
                {
                    ReturnBuffer(job.Rgba);
                }
            }
        }

        /// <summary>
        /// Burns the label geometry into the frame so a pulled capture set can be checked
        /// at a glance: markers on the arm or not, and the angle they were derived from.
        ///
        /// This is the artifact that would have caught the previous capture set within the
        /// first minute instead of after 4,559 frames — the markers sat on a chair, and
        /// nothing rendered that fact anywhere.
        ///
        /// Colours match synthetic QA: tip orange, midpoint green, hinge cyan.
        /// Coordinates are top-down, matching the flipped buffer and the label convention.
        /// </summary>
        private static void DrawQaOverlay(byte[] rgba, int w, int h, in QaOverlayInfo qa)
        {
            // Crop rect: yellow normally, magenta when the arc crop failed and a fallback
            // was substituted — fallback frames are the ones most likely to be junk.
            if (qa.CropW > 0 && qa.CropH > 0)
            {
                if (qa.CropWasFallback)
                    TinyTextRenderer.DrawRect(rgba, w, h, qa.CropX, qa.CropY, qa.CropW, qa.CropH, 255, 0, 255, 2);
                else
                    TinyTextRenderer.DrawRect(rgba, w, h, qa.CropX, qa.CropY, qa.CropW, qa.CropH, 255, 220, 0, 2);
            }

            // Readout. Scale 4 stays legible at 1280x960 when skimming a directory.
            const int scale = 4;
            int line = TinyTextRenderer.LineHeight(scale);
            int tx = 8, ty = 8;

            TinyTextRenderer.DrawText(rgba, w, h, $"#{qa.FrameIndex}", tx, ty, scale, 255, 255, 255);
            ty += line;
            TinyTextRenderer.DrawText(rgba, w, h, $"ANG {qa.HingeAngleDeg:F1}", tx, ty, scale, 255, 255, 255);
            ty += line;
            TinyTextRenderer.DrawText(rgba, w, h, $"RAW {qa.HingeAngleRaw:F1}", tx, ty, scale, 200, 200, 200);
            ty += line;
            TinyTextRenderer.DrawText(rgba, w, h, $"AGE {qa.HingeAgeSeconds:F3}", tx, ty, scale, 200, 200, 200);
            ty += line;
            TinyTextRenderer.DrawText(rgba, w, h, $"TRUST {qa.TrustFlags}", tx, ty, scale, 200, 200, 200);
            ty += line;

            if (!qa.Labeled)
            {
                TinyTextRenderer.DrawText(rgba, w, h,
                    UnlabeledReason(qa),
                    tx, ty, scale, 255, 80, 80);
                ty += line;
            }
            if (qa.CropWasFallback)
                TinyTextRenderer.DrawText(rgba, w, h, "CROP FALLBACK", tx, ty, scale, 255, 0, 255);

            DrawAngleGauge(rgba, w, h, qa);

            // Geometry is deliberately last. A peripheral arm can overlap the readout;
            // markers are the QA artifact's primary evidence and must never be replaced
            // by gray text pixels. Skeleton first so named markers remain unambiguous.
            if (qa.HingeVisible && qa.MidVisible)
                TinyTextRenderer.DrawLine(rgba, w, h, qa.HingeX, qa.HingeY,
                    qa.MidX, qa.MidY, 255, 255, 255, 2);
            if (qa.MidVisible && qa.TipVisible)
                TinyTextRenderer.DrawLine(rgba, w, h, qa.MidX, qa.MidY,
                    qa.TipX, qa.TipY, 255, 255, 255, 2);

            DrawMarker(rgba, w, h, qa.HingeX, qa.HingeY,
                qa.HingeProjected, qa.HingeVisible, 26, 217, 255);
            DrawMarker(rgba, w, h, qa.MidX, qa.MidY,
                qa.MidProjected, qa.MidVisible, 51, 255, 64);
            DrawMarker(rgba, w, h, qa.TipX, qa.TipY,
                qa.TipProjected, qa.TipVisible, 255, 140, 26);
        }

        private static string UnlabeledReason(in QaOverlayInfo qa)
        {
            if (!qa.AlignmentConfirmed) return "UNALIGNED";
            if (!qa.PriorsValid) return "NO PRIORS";
            if (!qa.HingeFresh) return "STALE BLE";
            return "UNLABELED";
        }

        private static void DrawMarker(byte[] rgba, int w, int h, int x, int y,
            bool projected, bool visible,
            byte r, byte g, byte b)
        {
            // A point behind/outside the camera has no meaningful in-image location.
            // Do not let its default (0,0) coordinate create a false marker in QA.
            if (!projected || x < 0 || y < 0 || x >= w || y >= h) return;

            // Filled when the keypoint is in frame, hollow when it projected outside —
            // an all-hollow overlay means the arm left the view, not that tracking broke.
            if (visible)
            {
                TinyTextRenderer.DrawFilledSquare(rgba, w, h, x, y, 4, r, g, b);
                TinyTextRenderer.DrawCrosshair(rgba, w, h, x, y, 16, 6, r, g, b);
            }
            else
            {
                TinyTextRenderer.DrawHollowSquare(rgba, w, h, x, y, 6, r, g, b);
            }
        }

        /// <summary>
        /// Horizontal bar showing where the hinge angle sits in its calibrated range.
        /// A sensor stuck at an endpoint, or reading outside the range it was calibrated
        /// for, is visible here without reading any numbers.
        /// </summary>
        private static void DrawAngleGauge(byte[] rgba, int w, int h, in QaOverlayInfo qa)
        {
            float lo = Mathf.Min(qa.HingeRangeMin, qa.HingeRangeMax);
            float hi = Mathf.Max(qa.HingeRangeMin, qa.HingeRangeMax);
            if (hi - lo < 1e-3f) return;

            int barW = Mathf.Min(400, w - 40);
            int barH = 18;
            int bx = 20, by = h - barH - 20;

            TinyTextRenderer.DrawRect(rgba, w, h, bx, by, barW, barH, 255, 255, 255, 2);

            float t = Mathf.Clamp01((qa.HingeAngleDeg - lo) / (hi - lo));
            int markerX = bx + Mathf.RoundToInt(t * barW);
            for (int dy = 0; dy <= barH; dy++)
                for (int dx = -3; dx <= 3; dx++)
                    TinyTextRenderer.SetPixel(rgba, w, h, markerX + dx, by + dy, 50, 255, 50);
        }

        /// <summary>
        /// Reverses row order. EncodeArrayToJPG writes buffer row 0 as the image BOTTOM
        /// (Unity texture convention), so a readback only needs this when it arrives
        /// top-down — ForearmKeypointDetector measures that per session rather than
        /// assuming it. Also used to give the QA overlay a top-down view.
        /// </summary>
        private static void FlipRowsInPlace(byte[] data, int width, int height, int bytesPerPixel)
        {
            int stride = width * bytesPerPixel;
            var tmp = new byte[stride];

            for (int y = 0; y < height / 2; y++)
            {
                int top = y * stride;
                int bottom = (height - 1 - y) * stride;

                Buffer.BlockCopy(data, top, tmp, 0, stride);
                Buffer.BlockCopy(data, bottom, data, top, stride);
                Buffer.BlockCopy(tmp, 0, data, bottom, stride);
            }
        }

        public void Dispose()
        {
            if (!_running) return;
            _running = false; // TryEnqueue refuses from here on

            // Drain what is already queued (at most queueDepth frames, whose labels were
            // already counted) instead of abandoning it — that lost the tail of every session.
            _queue.CompleteAdding();
            // Bounded wait: a hung write must not block domain reload or app shutdown.
            bool exited = _worker == null || _worker.Join(3000);
            // Disposing the collection under a still-running consumer would throw on its thread.
            if (exited) _queue.Dispose();
        }
    }
}
