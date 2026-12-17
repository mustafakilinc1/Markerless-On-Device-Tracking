using System.Collections.Generic;
using UnityEngine;

/// <summary>
/// Timing of the BLE angle stream as seen by the headset.
///
/// Legacy packets (A5 5A + float) carry no device time, so the only timestamp is the
/// arrival time on the Unity main thread, which includes BLE connection-interval
/// batching, the Java bridge and the UnitySendMessage hop. Every label and the
/// vision↔BLE latency fit inherit that jitter.
///
/// Timestamped packets (A5 5B + float + uint16 sequence + uint32 µs device clock) let
/// the arrival jitter be removed: offset = arrival − device time is smallest for the
/// packet that travelled fastest, so device time + (sliding-window minimum offset) is a
/// jitter-free measurement time on the Unity clock. What remains is the constant minimum
/// transport latency, which a one-off sync test (LED or tap) measures. Sequence numbers
/// expose dropped and coalesced notifications.
/// </summary>
public sealed class BleTimingStats
{
    private const int WindowPackets = 400;

    private readonly Queue<double> _offsets = new Queue<double>();
    private readonly Queue<float> _intervals = new Queue<float>();
    private readonly Queue<float> _residuals = new Queue<float>();

    private bool _haveDevice;
    private uint _lastDeviceMicros;
    private double _deviceUnwrapped;
    private ushort _lastSeq;
    private bool _haveSeq;
    private float _lastArrival = float.NaN;

    public long Packets { get; private set; }
    public long TimestampedPackets { get; private set; }
    public long DroppedBySequence { get; private set; }
    public double MinOffsetSec { get; private set; } = double.NaN;

    /// <summary>Record one parsed packet; returns its best measurement time on the
    /// Time.realtimeSinceStartup clock (arrival time for legacy packets).</summary>
    public float OnPacket(float arrivalRealtime, in ArmSensorData d)
    {
        Packets++;
        if (!float.IsNaN(_lastArrival))
            Push(_intervals, arrivalRealtime - _lastArrival);
        _lastArrival = arrivalRealtime;

        if (!d.hasDeviceTime) return arrivalRealtime;
        TimestampedPackets++;

        if (_haveSeq)
        {
            int gap = (ushort)(d.sequence - _lastSeq);
            if (gap > 1 && gap < 1000) DroppedBySequence += gap - 1;
        }
        _lastSeq = d.sequence;
        _haveSeq = true;

        if (_haveDevice)
        {
            uint delta = unchecked(d.deviceTimeMicros - _lastDeviceMicros);   // wraps cleanly
            _deviceUnwrapped += delta * 1e-6;
        }
        else
        {
            _deviceUnwrapped = d.deviceTimeMicros * 1e-6;
            _haveDevice = true;
        }
        _lastDeviceMicros = d.deviceTimeMicros;

        double offset = arrivalRealtime - _deviceUnwrapped;
        _offsets.Enqueue(offset);
        if (_offsets.Count > WindowPackets) _offsets.Dequeue();
        double min = double.MaxValue;
        foreach (double o in _offsets) if (o < min) min = o;
        MinOffsetSec = min;

        float measured = (float)(_deviceUnwrapped + min);
        Push(_residuals, arrivalRealtime - measured);
        return measured;
    }

    private static void Push(Queue<float> q, float v)
    {
        q.Enqueue(v);
        if (q.Count > WindowPackets) q.Dequeue();
    }

    private static void Percentiles(Queue<float> q, out float p50, out float p95, out float max)
    {
        p50 = p95 = max = float.NaN;
        if (q.Count == 0) return;
        var a = new List<float>(q);
        a.Sort();
        p50 = a[a.Count / 2];
        p95 = a[Mathf.Clamp(Mathf.RoundToInt(0.95f * (a.Count - 1)), 0, a.Count - 1)];
        max = a[a.Count - 1];
    }

    /// <summary>One log line: rate, inter-arrival spread, and (timestamped streams) loss and
    /// the arrival jitter the device clock removes.</summary>
    public string Summary()
    {
        Percentiles(_intervals, out float i50, out float i95, out float iMax);
        string s = $"pkts={Packets} interval p50={i50 * 1000f:F1}ms p95={i95 * 1000f:F1}ms max={iMax * 1000f:F0}ms"
                 + (i50 > 0f ? $" (~{1f / i50:F0} Hz)" : "");
        if (TimestampedPackets == 0)
            return s + " | legacy packets: no device clock — arrival jitter is in every timestamp";
        Percentiles(_residuals, out float r50, out float r95, out float rMax);
        return s + $" | timestamped={TimestampedPackets} dropped={DroppedBySequence}" +
               $" | arrival−measurement p50={r50 * 1000f:F1}ms p95={r95 * 1000f:F1}ms max={rMax * 1000f:F0}ms (removed)";
    }
}
