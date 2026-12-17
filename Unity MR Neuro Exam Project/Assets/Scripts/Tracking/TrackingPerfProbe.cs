using System.Collections;
using System.Collections.Generic;
using UnityEngine;

namespace Tracking
{
    /// <summary>
    /// On-device performance probe for the vision pipeline. Runs once, automatically, a few
    /// seconds after vision tracking is turned on; the user keeps the arm in view and holds
    /// still. Each window logs one [PerfProbe] line.
    ///
    /// <b>CapSweep</b> (default) — steps ForearmKeypointDetector.MaxDetectionsPerSecond through
    /// <see cref="sweepCaps"/> and reports, per cap, app fps, detections/s and the latency
    /// split. The figure to optimise is <c>fresh</c>: the average age of the newest
    /// measurement at any instant, e2e + half the detection period. It folds latency and
    /// update rate into one number. Every stage of the pipeline (camera hand-off, dispatch,
    /// readback) is quantised to app frames, so the fastest tracking is not simply the most
    /// detections per second.
    ///
    /// <b>InferenceAB</b> — toggles inference (and robot-arm splats, when any are enabled)
    /// to measure their GPU cost.
    ///
    /// The detector's original cap/pause and the splat visibility are restored afterwards.
    /// GPU time per window: the VrApi App= lines at the same timestamps (FrameTimingManager
    /// does not report GPU time on Quest).
    /// </summary>
    public sealed class TrackingPerfProbe : MonoBehaviour
    {
        public enum Mode { CapSweep, InferenceAB }

        [SerializeField] private Mode mode = Mode.CapSweep;
        [Tooltip("Start automatically this many seconds after vision tracking turns on " +
                 "(negative = never; call Run()).")]
        [SerializeField] private float autoStartDelaySec = -1f;
        [Tooltip("Length of each measured window, including a 1 s settle that is discarded.")]
        [SerializeField] private float windowSec = 8f;
        [Tooltip("CapSweep: detections/s caps to try. 0 = unlimited (back-to-back, held frames).")]
        [SerializeField] private float[] sweepCaps = { 0f, 12f, 10f, 8f, 6f };
        [Tooltip("InferenceAB: number of full on/off cycles.")]
        [SerializeField] private int cycles = 2;

        [SerializeField] private ForearmKeypointDetector detector;
        [SerializeField] private GaussianSplatVisibilityToggle splatToggle;
        [SerializeField] private KalmanPoseFusion poseFusion;

        private bool _ran;
        private bool _running;
        private float _visionOnSince = -1f;

        private void Awake()
        {
            if (detector == null) detector = FindFirstObjectByType<ForearmKeypointDetector>();
            if (splatToggle == null) splatToggle = FindFirstObjectByType<GaussianSplatVisibilityToggle>();
            if (poseFusion == null) poseFusion = FindFirstObjectByType<KalmanPoseFusion>();
        }

        private void Update()
        {
            if (_ran || _running || autoStartDelaySec < 0f || poseFusion == null) return;

            if (!poseFusion.IsVisionTracking) { _visionOnSince = -1f; return; }
            if (_visionOnSince < 0f) _visionOnSince = Time.realtimeSinceStartup;
            if (Time.realtimeSinceStartup - _visionOnSince >= autoStartDelaySec) Run();
        }

        public void Run()
        {
            if (_running || detector == null) return;
            StartCoroutine(mode == Mode.CapSweep ? CapSweep() : InferenceAB());
        }

        private struct Window
        {
            public float AppFps, FrameMs, WorstMs;
            public float DetPerSec, WaitMs, InferMs, InferFrames, E2eMs;
            public float FreshMs => DetPerSec > 0f ? E2eMs + 500f / DetPerSec : float.PositiveInfinity;
        }

        /// <summary>Settles 1 s, then measures the rest of the window.</summary>
        private IEnumerator Measure(System.Action<Window> done)
        {
            float settleEnd = Time.realtimeSinceStartup + 1f;
            while (Time.realtimeSinceStartup < settleEnd) yield return null;

            var before = detector.Totals;
            int frames = 0;
            float worst = 0f;
            float t0 = Time.realtimeSinceStartup;
            float end = t0 + Mathf.Max(windowSec - 1f, 1f);
            while (Time.realtimeSinceStartup < end)
            {
                yield return null;
                frames++;
                worst = Mathf.Max(worst, Time.unscaledDeltaTime * 1000f);
            }
            float span = Time.realtimeSinceStartup - t0;
            var after = detector.Totals;

            int completions = after.Completions - before.Completions;
            int dispatches = after.Dispatches - before.Dispatches;
            int c = Mathf.Max(completions, 1);
            done(new Window
            {
                AppFps = frames / span,
                FrameMs = span * 1000f / Mathf.Max(frames, 1),
                WorstMs = worst,
                DetPerSec = completions / span,
                WaitMs = (float)((after.SumWaitMs - before.SumWaitMs) / Mathf.Max(dispatches, 1)),
                InferMs = (float)((after.SumInferMs - before.SumInferMs) / c),
                InferFrames = (float)((after.SumInferFrames - before.SumInferFrames) / c),
                E2eMs = (float)((after.SumE2eMs - before.SumE2eMs) / c),
            });
        }

        private static string Format(Window w) =>
            $"app={w.AppFps:F1}fps frame={w.FrameMs:F1}ms worst={w.WorstMs:F0}ms | " +
            $"det={w.DetPerSec:F1}/s wait={w.WaitMs:F0}ms infer={w.InferMs:F0}ms/{w.InferFrames:F1}f " +
            $"e2e={w.E2eMs:F0}ms fresh={(float.IsInfinity(w.FreshMs) ? "n/a" : w.FreshMs.ToString("F0") + "ms")}";

        private IEnumerator CapSweep()
        {
            _running = true;
            float capWas = detector.MaxDetectionsPerSecond;
            bool pausedWas = detector.InferencePaused;
            detector.InferencePaused = false;

            Debug.Log($"[PerfProbe] START cap sweep [{string.Join(", ", sweepCaps)}] — keep the arm " +
                $"in view and hold still for ~{sweepCaps.Length * windowSec:F0}s.");

            var results = new List<(float cap, Window w)>();
            foreach (float cap in sweepCaps)
            {
                detector.MaxDetectionsPerSecond = cap;
                Window w = default;
                yield return Measure(r => w = r);
                results.Add((cap, w));
                Debug.Log($"[PerfProbe] cap={(cap > 0f ? cap.ToString("F0") + "/s" : "off"),-6} {Format(w)}");
            }

            var best = results[0];
            foreach (var r in results)
                if (r.w.FreshMs < best.w.FreshMs) best = r;
            Debug.Log($"[PerfProbe] DONE — freshest at cap={(best.cap > 0f ? best.cap.ToString("F0") + "/s" : "off")} " +
                $"(fresh={best.w.FreshMs:F0}ms, e2e={best.w.E2eMs:F0}ms, det={best.w.DetPerSec:F1}/s). " +
                $"Restored cap={(capWas > 0f ? capWas.ToString("F0") + "/s" : "off")}.");

            detector.MaxDetectionsPerSecond = capWas;
            detector.InferencePaused = pausedWas;
            _running = false;
            _ran = true;
        }

        private IEnumerator InferenceAB()
        {
            _running = true;
            // No enabled splat renderers (e.g. the Virtual Patient scene) → inference A/B only.
            bool hasSplats = splatToggle != null && splatToggle.RendererCount > 0;
            bool splatsWere = hasSplats && splatToggle.ModelVisible;
            bool pausedWas = detector.InferencePaused;

            var states = hasSplats
                ? new[] { ("infer+splats", true, true), ("splats-only", false, true),
                          ("neither", false, false), ("infer-only", true, false) }
                : new[] { ("infer-on", true, true), ("infer-off", false, true) };

            Debug.Log($"[PerfProbe] START inference A/B — hold still for ~{states.Length * cycles * windowSec:F0}s.");
            for (int c = 0; c < cycles; c++)
            {
                foreach (var (name, infer, splats) in states)
                {
                    detector.InferencePaused = !infer;
                    if (hasSplats) splatToggle.SetVisible(splats);
                    Window w = default;
                    yield return Measure(r => w = r);
                    Debug.Log($"[PerfProbe] cycle={c + 1}/{cycles} state={name,-12} {Format(w)}");
                }
            }

            detector.InferencePaused = pausedWas;
            if (hasSplats) splatToggle.SetVisible(splatsWere);
            Debug.Log("[PerfProbe] DONE — state restored.");
            _running = false;
            _ran = true;
        }
    }
}
