using System;
using System.Diagnostics;
using System.Reflection;
using System.Text;
using GaussianSplatting.Runtime;
using UnityEditor;
using UnityEngine;
using UnityEngine.Experimental.Rendering;
using UnityEngine.Rendering;
using Debug = UnityEngine.Debug;

/// <summary>
/// Measures and checks the shared Gaussian-splat pipeline for the splats in the open scene,
/// seen from Camera.main with a Quest-like stereo setup (100° FOV, 1680x1760 per eye):
/// <list type="bullet">
///   <item><see cref="Run"/>: stage times (view data + sort, per-eye draw) and a sort check.</item>
///   <item><see cref="Capture"/> / <see cref="CaptureComposite"/>: the accumulation buffer or the
///         final composited colour for one view, and <see cref="Compare"/> to diff two of them.
///         Use these to prove a pipeline change is image-neutral, or to put a number on its cost.</item>
/// </list>
///
/// <para>Times are CPU wall time around a GPU-synchronising readback, the best of several rounds
/// after a warm-up (laptop GPU clocks ramp), so they are GPU-bound stage costs on this machine.
/// Absolute numbers don't transfer to Quest; ratios between runs do. Keep each run short: the
/// editor's D3D12 device has hung before under long synchronous loops.</para>
/// </summary>
public static class SplatRenderBenchmark
{
    const BindingFlags kAll = BindingFlags.Instance | BindingFlags.Static | BindingFlags.Public | BindingFlags.NonPublic;
    const int kWidth = 1680, kHeight = 1760;

    [MenuItem("Tools/Gaussian Splats/Benchmark Render Stages")]
    static void MenuRun() => Debug.Log(Run());

    // Reflection handles into the package's internal render system.
    class Pipeline
    {
        public Type sysT, viewsT;
        public object sys;
        public MethodInfo prepare, draw;

        public static Pipeline Get()
        {
            var asm = typeof(GaussianSplatRenderer).Assembly;
            var p = new Pipeline
            {
                sysT = asm.GetType("GaussianSplatting.Runtime.GaussianSplatRenderSystem"),
                viewsT = asm.GetType("GaussianSplatting.Runtime.SplatViews"),
            };
            p.sys = p.sysT.GetProperty("instance", kAll).GetValue(null);
            p.prepare = p.sysT.GetMethod("PrepareSplats", kAll);
            p.draw = p.sysT.GetMethod("DrawSplats", kAll);
            // GpuSorting sets its keywords on the compute shader once; a shader reimport resets them.
            p.sysT.GetField("m_Sorter", kAll).SetValue(p.sys, null);
            return p;
        }

        public bool Gather(Camera cam) => (bool)sysT.GetMethod("GatherSplatsForCamera", kAll).Invoke(sys, new object[] { cam });
        public GraphicsBuffer drawArgs => (GraphicsBuffer)sysT.GetField("m_DrawArgs", kAll).GetValue(sys);

        // Stereo: eye 1 is eye 0 shifted by an IPD. Mono: both eyes are `view`.
        public object Views(Camera cam, Matrix4x4 view, int width, int height, bool stereo)
        {
            var views = viewsT.GetMethod("ForCamera", kAll).Invoke(null, new object[] { cam, false, new Vector2(width, height) });
            var proj = GL.GetGPUProjectionMatrix(Matrix4x4.Perspective(100f, (float)width / height, 0.05f, 100f), true);
            viewsT.GetField("eyeCount").SetValue(views, stereo ? 2 : 1);
            viewsT.GetField("view0").SetValue(views, view);
            viewsT.GetField("view1").SetValue(views, stereo ? Matrix4x4.Translate(new Vector3(-0.063f, 0, 0)) * view : view);
            viewsT.GetField("sortView").SetValue(views, view);
            viewsT.GetField("shOrigin").SetValue(views, (Vector3)view.inverse.GetColumn(3));
            viewsT.GetField("proj0").SetValue(views, proj);
            viewsT.GetField("proj1").SetValue(views, proj);
            return views;
        }
    }

    static RenderTexture NewAccumTarget(int width, int height)
    {
        var rt = new RenderTexture(width, height, 0, GraphicsFormat.R16G16B16A16_SFloat) { filterMode = FilterMode.Bilinear };
        rt.Create();
        return rt;
    }

    public static string Run(int width = kWidth, int height = kHeight, int iterations = 10)
    {
        var cam = Camera.main;
        if (cam == null) return "No Camera.main";
        var p = Pipeline.Get();
        if (!p.Gather(cam)) return "No active splats";
        var views = p.Views(cam, cam.worldToCameraMatrix, width, height, true);

        var renderers = UnityEngine.Object.FindObjectsByType<GaussianSplatRenderer>(FindObjectsSortMode.None);
        var savedNth = new int[renderers.Length];
        for (int i = 0; i < renderers.Length; i++) savedNth[i] = renderers[i].m_SortNthFrame;
        var rts = new[] { NewAccumTarget(width, height), NewAccumTarget(width, height) };

        var args = new uint[6];
        double Time(Action<CommandBuffer> record)
        {
            var cb = new CommandBuffer();
            record(cb);
            for (int i = 0; i < 5; i++) Graphics.ExecuteCommandBuffer(cb);
            p.drawArgs.GetData(args);
            double best = double.MaxValue;
            for (int round = 0; round < 5; round++)
            {
                var sw = Stopwatch.StartNew();
                for (int i = 0; i < iterations; i++) Graphics.ExecuteCommandBuffer(cb);
                p.drawArgs.GetData(args);
                best = Math.Min(best, sw.Elapsed.TotalMilliseconds / iterations);
            }
            cb.Release();
            return best;
        }
        void Prep(CommandBuffer cb) => p.prepare.Invoke(p.sys, new object[] { cb, cam, views });

        var sb = new StringBuilder();
        try
        {
            foreach (var r in renderers) r.m_SortNthFrame = 1;
            double tPrep = Time(Prep);
            uint visible = args[5]; // [5] = visible count, [1] = batch count
            string sortCheck = CheckSorted(p, visible);

            // A prepare that keeps the previous order: same camera and layout, and a sort interval
            // the frame counter won't hit while this recording is replayed.
            foreach (var r in renderers) r.m_SortNthFrame = 30;
            p.sysT.GetField("m_FrameCounter", kAll).SetValue(p.sys, 1);
            double tReuse = Time(Prep);

            foreach (var r in renderers) r.m_SortNthFrame = 1;
            Time(Prep); // leave a fresh sort for the draw
            double tDraw = Time(cb =>
            {
                for (int e = 0; e < 2; e++)
                {
                    cb.SetRenderTarget(rts[e]);
                    cb.ClearRenderTarget(false, true, Color.clear);
                    p.draw.Invoke(p.sys, new object[] { cb, e, views });
                }
            });

            long total = 0;
            foreach (var r in renderers) if (r.isActiveAndEnabled) total += r.splatCount;
            sb.Append($"{SystemInfo.graphicsDeviceName} {width}x{height}x2 | splats={total:N0} visible={visible:N0}\n");
            // prepare = view data + sort, as on every frame with m_SortNthFrame = 1; reuse = view
            // data only, on frames that keep the previous order (m_SortNthFrame > 1).
            sb.Append($"prepare={tPrep:F2}ms (reuse-order frame {tReuse:F2}ms) draw(2 eyes)={tDraw:F2}ms total={tPrep + tDraw:F2}ms | {sortCheck}");
        }
        finally
        {
            for (int i = 0; i < renderers.Length; i++) renderers[i].m_SortNthFrame = savedNth[i];
            foreach (var rt in rts) rt.Release();
        }
        return sb.ToString();
    }

    /// <summary>
    /// Eye 0's raw accumulation buffer seen from <paramref name="view"/> (world-to-camera):
    /// (Y, chroma, depth, 1) * alpha, chroma checkerboarded -- see RenderGaussianSplats.shader.
    /// </summary>
    public static Color[] Capture(Matrix4x4 view, int width = kWidth, int height = kHeight)
    {
        var cam = Camera.main;
        var p = Pipeline.Get();
        p.Gather(cam);
        var views = p.Views(cam, view, width, height, false);
        var accum = NewAccumTarget(width, height);
        var cb = new CommandBuffer();
        p.prepare.Invoke(p.sys, new object[] { cb, cam, views });
        cb.SetRenderTarget(accum);
        cb.ClearRenderTarget(false, true, Color.clear);
        p.draw.Invoke(p.sys, new object[] { cb, 0, views });
        Graphics.ExecuteCommandBuffer(cb);
        cb.Release();
        var pixels = ReadBack(accum);
        accum.Release();
        return pixels;
    }

    /// <summary>
    /// What the real composite shader outputs for eye 0 (premultiplied colour + coverage, depth
    /// test off), converted to display space. <paramref name="splatScale"/> renders the splats
    /// at a lower resolution, like the feature's m_ResolutionScale, to cover the upsampling path.
    /// </summary>
    public static Color[] CaptureComposite(Matrix4x4 view, int width = kWidth, int height = kHeight, float splatScale = 1f)
    {
        var cam = Camera.main;
        var p = Pipeline.Get();
        p.Gather(cam);
        int sw = Mathf.RoundToInt(width * splatScale), sh = Mathf.RoundToInt(height * splatScale);
        var views = p.Views(cam, view, sw, sh, false);
        var accum = NewAccumTarget(sw, sh);
        var output = NewAccumTarget(width, height);
        var composite = (Material)p.sysT.GetMethod("FindCompositeMaterial", kAll).Invoke(p.sys, null);

        var cb = new CommandBuffer();
        p.prepare.Invoke(p.sys, new object[] { cb, cam, views });
        cb.SetRenderTarget(accum);
        cb.ClearRenderTarget(false, true, Color.clear);
        p.draw.Invoke(p.sys, new object[] { cb, 0, views });
        cb.SetRenderTarget(output);
        cb.ClearRenderTarget(false, true, Color.clear);
        var props = new MaterialPropertyBlock();
        props.SetTexture("_GaussianSplatRT", accum);
        props.SetTexture("_GaussianSplatRTEye1", accum);
        props.SetVector("_BlitScaleBias", new Vector4(1, 1, 0, 0));
        props.SetFloat("_SplatDepthTest", 0f);
        cb.DrawProcedural(Matrix4x4.identity, composite, 0, MeshTopology.Triangles, 3, 1, props);
        Graphics.ExecuteCommandBuffer(cb);
        cb.Release();

        var pixels = ReadBack(output);
        accum.Release();
        output.Release();
        // The composite converted the premultiplied sRGB value to linear; invert exactly that so
        // Compare's 2/255 threshold is in display units.
        if (QualitySettings.activeColorSpace == ColorSpace.Linear)
            for (int i = 0; i < pixels.Length; i++)
            {
                var c = pixels[i];
                pixels[i] = new Color(Mathf.LinearToGammaSpace(Mathf.Max(c.r, 0)), Mathf.LinearToGammaSpace(Mathf.Max(c.g, 0)),
                    Mathf.LinearToGammaSpace(Mathf.Max(c.b, 0)), c.a);
            }
        return pixels;
    }

    static Color[] ReadBack(RenderTexture rt)
    {
        var tex = new Texture2D(rt.width, rt.height, TextureFormat.RGBAHalf, false, true);
        var prev = RenderTexture.active;
        RenderTexture.active = rt;
        tex.ReadPixels(new Rect(0, 0, rt.width, rt.height), 0, 0);
        RenderTexture.active = prev;
        var pixels = tex.GetPixels();
        UnityEngine.Object.DestroyImmediate(tex);
        return pixels;
    }

    /// <summary>
    /// PSNR (dB) of two premultiplied images composited over mid grey, plus the share of pixels
    /// whose largest channel error exceeds 2/255 (visible in 8-bit output). Only pixels either
    /// image covers count, so empty background doesn't inflate the score.
    /// </summary>
    public static string Compare(Color[] reference, Color[] test)
    {
        const float bg = 0.5f;
        double se = 0; long n = 0, visible = 0;
        for (int i = 0; i < reference.Length; i++)
        {
            Color r = reference[i], t = test[i];
            if (r.a < 1f / 255f && t.a < 1f / 255f) continue;
            n++;
            float maxErr = 0;
            for (int c = 0; c < 3; c++)
            {
                float a = Mathf.Clamp01(r[c] + (1 - r.a) * bg), b = Mathf.Clamp01(t[c] + (1 - t.a) * bg);
                float d = a - b;
                se += d * d;
                maxErr = Mathf.Max(maxErr, Mathf.Abs(d));
            }
            if (maxErr > 2f / 255f) visible++;
        }
        if (n == 0) return "no coverage";
        double mse = se / (3.0 * n);
        double psnr = mse <= 0 ? double.PositiveInfinity : 10 * Math.Log10(1.0 / mse);
        return $"PSNR={psnr:F1}dB, >2/255 on {100.0 * visible / n:F2}% of {n:N0} covered px";
    }

    // Reads back the sorted keys: the first `visible` must be non-decreasing and not the culled key.
    static string CheckSorted(Pipeline p, uint visible)
    {
        var keys = (GraphicsBuffer)p.sysT.GetField("m_GlobalSortKeys", kAll).GetValue(p.sys);
        int count = (int)p.sysT.GetField("m_GlobalCount", kAll).GetValue(p.sys);
        if (keys == null || count == 0) return "sort check: n/a";
        var data = new uint[Math.Min(count, keys.count)];
        keys.GetData(data, 0, 0, data.Length);
        int n = (int)Math.Min(visible, (uint)data.Length);
        int bad = 0, culledInVisible = 0;
        for (int i = 1; i < n; i++) if (data[i] < data[i - 1]) bad++;
        for (int i = 0; i < n; i++) if (data[i] == 0xFFFF) culledInVisible++;
        return bad == 0 && culledInVisible == 0 ? "sort OK" : $"SORT BROKEN: {bad} inversions, {culledInVisible} culled keys in visible range";
    }
}
