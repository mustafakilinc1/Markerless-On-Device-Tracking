using System;
using System.Diagnostics;
using System.Threading;
using UnityEngine;

namespace Experiment
{
    /// <summary>
    /// Shared precise UTC clock: a UTC anchor taken once at an edge of DateTime.UtcNow, advanced by a
    /// Stopwatch (never raw DateTime.UtcNow per call). The main thread publishes (stopwatch ticks,
    /// Time.realtimeSinceStartupAsDouble) pairs every frame so any thread can convert between
    /// realtime_s and UTC ns. The Experiment PC display scene reuses this class.
    /// </summary>
    public static class ExperimentClock
    {
        private sealed class Pair
        {
            public long Ticks;
            public double Realtime;
        }

        private static readonly Stopwatch Watch;
        private static readonly long AnchorNs;
        private static Pair _pair;

        static ExperimentClock()
        {
            // Wait (<= ~50 ms) for DateTime.UtcNow to tick over so the anchor sits on an edge.
            long first = DateTime.UtcNow.Ticks;
            var spin = Stopwatch.StartNew();
            long now = first;
            while (now == first && spin.ElapsedMilliseconds < 50) now = DateTime.UtcNow.Ticks;
            Watch = Stopwatch.StartNew();
            AnchorNs = (now - DateTime.UnixEpoch.Ticks) * 100L;
            Publish();
        }

        /// <summary>Precise UTC in nanoseconds since the Unix epoch.</summary>
        public static long UtcNs => AnchorNs + ElapsedNs(Watch.ElapsedTicks);

        private static long ElapsedNs(long ticks)
        {
            long freq = Stopwatch.Frequency;
            return (ticks / freq) * 1_000_000_000L + (ticks % freq) * 1_000_000_000L / freq;
        }

        /// <summary>Main thread, once per frame (done automatically by ExperimentClockDriver).</summary>
        public static void Publish()
        {
            long t = Watch.ElapsedTicks;
            double rt = Time.realtimeSinceStartupAsDouble;
            Volatile.Write(ref _pair, new Pair { Ticks = t, Realtime = rt });
        }

        /// <summary>Estimate of Time.realtimeSinceStartupAsDouble right now; safe on any thread.</summary>
        public static double RealtimeNow()
        {
            Pair p = Volatile.Read(ref _pair);
            return p.Realtime + (Watch.ElapsedTicks - p.Ticks) / (double)Stopwatch.Frequency;
        }

        /// <summary>Converts a realtime_s value to UTC ns using the latest published pair.</summary>
        public static long RealtimeToUtcNs(double realtimeS)
        {
            Pair p = Volatile.Read(ref _pair);
            double dt = realtimeS - p.Realtime;
            return AnchorNs + ElapsedNs(p.Ticks) + (long)Math.Round(dt * 1e9);
        }

        public static string UtcNsToIso(long utcNs)
        {
            long ticks = DateTime.UnixEpoch.Ticks + utcNs / 100L;
            return new DateTime(ticks, DateTimeKind.Utc).ToString("o");
        }
    }

    /// <summary>Publishes clock pairs every frame; created automatically.</summary>
    [DefaultExecutionOrder(-32000)]
    public sealed class ExperimentClockDriver : MonoBehaviour
    {
        private static bool _created;

        [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.BeforeSceneLoad)]
        private static void Create()
        {
            if (_created) return;
            _created = true;
            var go = new GameObject(nameof(ExperimentClockDriver));
            DontDestroyOnLoad(go);
            go.AddComponent<ExperimentClockDriver>();
        }

        private void Update() => ExperimentClock.Publish();
        private void LateUpdate() => ExperimentClock.Publish();
    }
}
