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
    }
}
