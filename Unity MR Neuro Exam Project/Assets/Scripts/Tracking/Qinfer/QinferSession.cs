using System;
using System.Runtime.InteropServices;
using System.Text;
using Microsoft.Win32.SafeHandles;

namespace QuestInference
{
    /// <summary>A host-tensor inference session for ft_016_epoch1. Create and run it on a worker thread.</summary>
    public sealed class QinferSession : IDisposable
    {
        public const int ImageLength = 3 * 192 * 192;
        public const int ViewLength = 8;
        public const int HeatmapLength = 3 * 48 * 48;
        private const string Library = "qinfer_unity";
        private readonly SessionHandle handle;
        private readonly byte[] error = new byte[1024];
        private readonly object sync = new object();

        public enum Mode { Float32, Float16Activations }

        public sealed class Output
        {
            public readonly float[] Heatmaps = new float[HeatmapLength];
            public readonly float[] Keypoints = new float[6];
            public readonly float[] Presence = new float[3];
            public float AngleDegrees;
            public float AngleSigmaDegrees;
        }

        public QinferSession(string dataDirectory, string shaderDirectory, Mode mode = Mode.Float32,
            string tunePath = null)
        {
            int status = qi_create(Utf8(dataDirectory), Utf8(shaderDirectory), Utf8(tunePath),
                (int)mode, out IntPtr session, error, (uint)error.Length);
            ThrowOnError(status);
            handle = new SessionHandle(session);
        }

        /// <summary>Round 4: create from qinfer CLI flags, e.g. "--variant opt3m --precision f16s --w32 --f32-tensors e1a
        /// --tune file.json --split-max-us 1800 --chunks 3". Split and chunk plans are measured at creation.</summary>
        public QinferSession(string dataDirectory, string shaderDirectory, string options)
        {
            int status = qi_create_opts(Utf8(dataDirectory), Utf8(shaderDirectory), Utf8(options ?? ""),
                out IntPtr session, error, (uint)error.Length);
            ThrowOnError(status);
            handle = new SessionHandle(session);
        }

        /// <summary>Number of command-buffer chunks (1 unless created with --chunks K).</summary>
        public int ChunkCount { get { lock (sync) return qi_chunk_count(handle); } }

        /// <summary>Split plan and chunk cut points chosen at creation.</summary>
        public string Describe()
        {
            var text = new byte[512];
            lock (sync) qi_describe(handle, text, (uint)text.Length);
            return Encoding.UTF8.GetString(text, 0, Math.Max(0, Array.IndexOf(text, (byte)0)));
        }

        /// <summary>Frame-spread inference, step 1: upload the input (the next RunChunk(0) consumes it).</summary>
        public void SetInput(float[] image, float[] view)
        {
            lock (sync) ThrowOnError(qi_set_input(handle, image, (uint)(image?.Length ?? 0), view, (uint)(view?.Length ?? 0), error, (uint)error.Length));
        }

        /// <summary>Step 2: run chunk index (0..ChunkCount-1, in order, e.g. one per frame). True after the last chunk.</summary>
        public bool RunChunk(int index)
        {
            lock (sync)
            {
                int status = qi_run_chunk(handle, index, error, (uint)error.Length);
                if (status < 0) ThrowOnError(status);
                return status == 1;
            }
        }

        /// <summary>Step 3: copy the outputs of the last completed inference.</summary>
        public void GetOutput(Output output)
        {
            if (output == null) throw new ArgumentNullException(nameof(output));
            lock (sync)
                ThrowOnError(qi_get_output(handle, output.Heatmaps, output.Keypoints, output.Presence,
                    out output.AngleDegrees, out output.AngleSigmaDegrees, error, (uint)error.Length));
        }

        public void Run(float[] image, float[] view, Output output)
        {
            if (image == null || image.Length != ImageLength)
                throw new ArgumentException("Expected a 192x192 RGB tensor in NCHW order.", nameof(image));
            if (view == null || view.Length != ViewLength)
                throw new ArgumentException("Expected eight view features.", nameof(view));
            if (output == null)
                throw new ArgumentNullException(nameof(output));

            lock (sync)
            {
                if (handle.IsClosed)
                    throw new ObjectDisposedException(nameof(QinferSession));
                int status = qi_run(handle, image, (uint)image.Length, view, (uint)view.Length,
                    output.Heatmaps, output.Keypoints, output.Presence,
                    out output.AngleDegrees, out output.AngleSigmaDegrees, error, (uint)error.Length);
                ThrowOnError(status);
            }
        }

        public void Dispose()
        {
            lock (sync)
                handle.Dispose();
        }

        private static byte[] Utf8(string path) =>
            path == null ? null : Encoding.UTF8.GetBytes(path + "\0");

        private void ThrowOnError(int status)
        {
            if (status != 0)
                throw new InvalidOperationException(Encoding.UTF8.GetString(error, 0, Array.IndexOf(error, (byte)0)));
        }

        private sealed class SessionHandle : SafeHandleZeroOrMinusOneIsInvalid
        {
            internal SessionHandle(IntPtr session) : base(true) => SetHandle(session);

            protected override bool ReleaseHandle()
            {
                qi_destroy(handle);
                return true;
            }
        }

        [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
        private static extern int qi_create(byte[] data, byte[] shaders, byte[] tune, int mode,
            out IntPtr session, [Out] byte[] error, uint errorSize);

        [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
        private static extern int qi_run(SessionHandle session, float[] image, uint imageCount, float[] view,
            uint viewCount, [Out] float[] heatmaps, [Out] float[] keypoints, [Out] float[] presence,
            out float angle, out float sigma, [Out] byte[] error, uint errorSize);

        [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
        private static extern void qi_destroy(IntPtr session);

        [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
        private static extern int qi_create_opts(byte[] data, byte[] shaders, byte[] options,
            out IntPtr session, [Out] byte[] error, uint errorSize);

        [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
        private static extern int qi_chunk_count(SessionHandle session);

        [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
        private static extern int qi_set_input(SessionHandle session, float[] image, uint imageCount, float[] view,
            uint viewCount, [Out] byte[] error, uint errorSize);

        [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
        private static extern int qi_run_chunk(SessionHandle session, int index, [Out] byte[] error, uint errorSize);

        [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
        private static extern int qi_get_output(SessionHandle session, [Out] float[] heatmaps, [Out] float[] keypoints,
            [Out] float[] presence, out float angle, out float sigma, [Out] byte[] error, uint errorSize);

        [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
        private static extern int qi_describe(SessionHandle session, [Out] byte[] text, uint textSize);

        // ── Direct camera pipeline (camdirect mode 3; contract-camdirect.md) ─────────────
        // These calls do NOT take the session lock: the camera thread runs qi_run inside the
        // native library itself, one request at a time (native "busy" is the guard).

        [StructLayout(LayoutKind.Sequential)]
        public struct DirectRequest
        {
            public int RequestId, CropX, CropY, CropSide;
            public float V0, V1, V2, V3, V4, V5, V6, V7;
        }

        [StructLayout(LayoutKind.Sequential)]
        public struct DirectResult
        {
            public int RequestId, Status, CropX, CropY, CropSide, FrameW, FrameH;
            public long SensorTsNs, ArrivalNs, PrepStartNs, PrepEndNs, RunEndNs;
        }

        /// <summary>Raw QiSession* for the Java camera thread (CamDirectNative.nativeOnFrame).</summary>
        public long NativeHandle => handle.DangerousGetHandle().ToInt64();

        /// <summary>CLOCK_MONOTONIC nanoseconds, the clock of SENSOR_TIMESTAMP on this device.</summary>
        public static long NowNs() => qi_now_ns();

        public int DirectConfig(int yuvMatrix, int flags) => qi_direct_config(handle, yuvMatrix, flags);

        public int DirectSetRequest(int requestId, int cropX, int cropY, int cropSide, float[] view)
        {
            var r = new DirectRequest
            {
                RequestId = requestId, CropX = cropX, CropY = cropY, CropSide = cropSide,
                V0 = view[0], V1 = view[1], V2 = view[2], V3 = view[3],
                V4 = view[4], V5 = view[5], V6 = view[6], V7 = view[7],
            };
            return qi_direct_set_request(handle, ref r);
        }

        public int DirectCancel() => qi_direct_cancel(handle);
        public bool DirectBusy => qi_direct_busy(handle) != 0;

        /// <summary>0 idle, 1 pending (posted, waiting for a camera frame), 2 running (preprocess + qinfer in flight).</summary>
        public int DirectState => qi_direct_state(handle);

        /// <summary>Blocks up to timeoutMs while a run is in flight; true if a result is ready to poll.</summary>
        public bool DirectWait(int timeoutMs) => qi_direct_wait(handle, timeoutMs) != 0;

        /// <summary>Blocks up to timeoutMs through PENDING and RUNNING; true if a result is ready to poll.</summary>
        public bool DirectWaitDone(int timeoutMs) => qi_direct_wait_done(handle, timeoutMs) != 0;

        public int DirectSetPreview(int intervalMs) => qi_direct_set_preview(handle, intervalMs);

        /// <summary>Newest crop preview (192x192 RGBA8, rows bottom-up) if one arrived since the last call.</summary>
        public bool DirectGetPreview(byte[] rgba, out int requestId) =>
            qi_direct_get_preview(handle, rgba, rgba.Length, out requestId) == 1;

        /// <summary>True (and fills the outputs) when a new direct result is ready.</summary>
        public bool DirectPoll(out DirectResult result, Output output)
        {
            float sigma;
            var sigmaBuf = directSigma;
            int got = qi_direct_poll(handle, out result, output.Heatmaps, output.Keypoints, output.Presence,
                out output.AngleDegrees, sigmaBuf);
            sigma = sigmaBuf[0];
            output.AngleSigmaDegrees = sigma;
            return got == 1;
        }
        private readonly float[] directSigma = new float[1];

        public string DirectLastError()
        {
            var text = new byte[256];
            qi_direct_last_error(handle, text, (uint)text.Length);
            return Encoding.UTF8.GetString(text, 0, Math.Max(0, Array.IndexOf(text, (byte)0)));
        }

        public int DirectArmDebug() => qi_direct_arm_debug(handle);

        /// <summary>Debug capture of the next processed frame: full-res RGB8 (top-down), the exact tensor and the
        /// request used. rgb must hold at least 1280*960*3 bytes, tensor ImageLength floats.</summary>
        public bool DirectGetDebug(byte[] rgb, float[] tensor, out int w, out int h, out long sensorTsNs,
            out DirectRequest req)
        {
            int got = qi_direct_get_debug(handle, rgb, rgb.Length, tensor, out w, out h, out sensorTsNs, out req);
            return got == 1;
        }

        /// <summary>The same CPU preprocess as the direct path, on an RGB8 image (parity test).</summary>
        public static int PreprocessRgb(byte[] rgb, int w, int h, int rowStride, int cropX, int cropY, int cropSide,
            int flags, float[] tensor) =>
            qi_preprocess_rgb(rgb, w, h, rowStride, cropX, cropY, cropSide, flags, tensor);

        [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
        private static extern long qi_now_ns();

        [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
        private static extern int qi_direct_config(SessionHandle session, int yuvMatrix, int flags);

        [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
        private static extern int qi_direct_set_request(SessionHandle session, ref DirectRequest request);

        [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
        private static extern int qi_direct_cancel(SessionHandle session);

        [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
        private static extern int qi_direct_busy(SessionHandle session);

        [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
        private static extern int qi_direct_state(SessionHandle session);

        [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
        private static extern int qi_direct_wait(SessionHandle session, int timeoutMs);

        [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
        private static extern int qi_direct_wait_done(SessionHandle session, int timeoutMs);

        [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
        private static extern int qi_direct_set_preview(SessionHandle session, int intervalMs);

        [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
        private static extern int qi_direct_get_preview(SessionHandle session, [Out] byte[] rgba, int capacity,
            out int requestId);

        [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
        private static extern int qi_direct_poll(SessionHandle session, out DirectResult result,
            [Out] float[] heatmaps, [Out] float[] keypoints, [Out] float[] presence, out float angle,
            [Out] float[] sigma);

        [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
        private static extern int qi_direct_last_error(SessionHandle session, [Out] byte[] text, uint textSize);

        [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
        private static extern int qi_direct_arm_debug(SessionHandle session);

        [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
        private static extern int qi_direct_get_debug(SessionHandle session, [Out] byte[] rgb, int rgbCapacity,
            [Out] float[] tensor, out int w, out int h, out long sensorTsNs, out DirectRequest request);

        [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
        private static extern int qi_preprocess_rgb(byte[] rgb, int w, int h, int rowStride, int cropX, int cropY,
            int cropSide, int flags, [Out] float[] outTensor);
    }
}
