// ──────────────────────────────────────────────────────────────
// ArmSensorData.cs
// Direct port of SensorDataModel.swift from the AVP project.
//
// DATA FORMAT (2026-05 update from robot team):
//   The microcontroller now sends binary-framed data over BLE:
//     [0xA5] [0x5A] [float32 little-endian IEEE-754]  (6 bytes)
//   The Java bridge hex-encodes the raw bytes before forwarding
//   to C# (e.g. "A55A0000A041" → header + 20.0f).
//   Legacy ASCII CSV format is still supported for backward compat.
// ──────────────────────────────────────────────────────────────

using System;
using System.Globalization;
using System.Text;
using UnityEngine;

/// <summary>
/// Represents a single parsed sensor packet from the arm trainer
/// microcontroller.
///
/// <para><b>Binary frame (2026-05, preferred):</b></para>
/// <code>
///   [0xA5] [0x5A] [float32 LE]   (6 bytes total)
///     │       │        └── joint angle in degrees (IEEE-754)
///     └───────┴──────── header to disambiguate different sends
/// </code>
///
/// <para><b>Legacy ASCII CSV (still supported):</b></para>
/// <code>
///   "45.2,12.1,0.5\n"
///     │     │    └── velocity  (deg/s)
///     │     └─────── force     (Newtons, load cell)
///     └───────────── flexAngle (degrees)
/// </code>
///
/// Also handles:
///   • "time, angle_deg, angle_rad" (3 fields – joint_data.csv)
///   • "value1, value2"             (2 fields)
///   • "angle"                      (1 field  – raw angle only)
/// </summary>
[Serializable]
public struct ArmSensorData : IEquatable<ArmSensorData>
{
    /// <summary>Forearm flexion / extension angle in degrees.</summary>
    public float flexAngle;

    /// <summary>Load-cell reading in Newtons.</summary>
    public float force;

    /// <summary>Angular velocity in degrees / second.</summary>
    public float velocity;

    /// <summary>True for A5 5B frames, which carry the two fields below.</summary>
    public bool hasDeviceTime;
    /// <summary>Microcontroller packet counter (wraps at 65536).</summary>
    public ushort sequence;
    /// <summary>Microcontroller clock at the angle sample, microseconds (wraps ~71 min).</summary>
    public uint deviceTimeMicros;

    public ArmSensorData(float flexAngle, float force = 0f, float velocity = 0f)
    {
        this.flexAngle = flexAngle;
        this.force     = force;
        this.velocity  = velocity;
        hasDeviceTime = false;
        sequence = 0;
        deviceTimeMicros = 0;
    }

    // ── Binary frame constants ────────────────────────────────────

    /// <summary>First header byte (0xA5).</summary>
    private const byte HEADER_0 = 0xA5;
    /// <summary>Second header byte (0x5A).</summary>
    private const byte HEADER_1 = 0x5A;
    /// <summary>Total frame length: 2 header + 4 float = 6 bytes.</summary>
    private const int  FRAME_LENGTH = 6;
    /// <summary>Second header byte of the TIMESTAMPED frame (0x5B):
    /// [A5][5B][float32 angle][uint16 sequence][uint32 device µs], all little-endian,
    /// 12 bytes. Proposed 2026-10-14 so the headset can remove BLE arrival jitter and count
    /// dropped notifications; the 6-byte A5 5A frame stays fully supported.</summary>
    private const byte HEADER_1_TIMESTAMPED = 0x5B;
    private const int  FRAME_LENGTH_TIMESTAMPED = 12;

    // ── Primary Parser ──────────────────────────────────────────

    /// <summary>
    /// Try to parse a sensor payload string.  Attempts binary (hex)
    /// decoding first (new robot firmware), then falls back to ASCII CSV.
    /// </summary>
    public static bool TryParse(string payload, out ArmSensorData result)
    {
        result = default;
        if (string.IsNullOrWhiteSpace(payload))
            return false;

        string trimmed = payload.Trim();

        // ── 1) Try hex-encoded binary frame (A5 5A + float32 LE) ────
        if (TryParseHex(trimmed, out result))
            return true;

        // ── 2) Fallback: legacy ASCII CSV ───────────────────────────
        return TryParseCsv(trimmed, out result);
    }

    // ── Binary / Hex Parser ──────────────────────────────────────

    /// <summary>
    /// Decode a hex string from the Java bridge, validate the A5 5A
    /// header, and extract the 4-byte little-endian float.
    /// </summary>
    public static bool TryParseHex(string hex, out ArmSensorData result)
    {
        result = default;

        // 12 hex chars for the 6-byte A5 5A frame, 24 for the 12-byte A5 5B frame.
        bool legacy = hex.Length == FRAME_LENGTH * 2
            && hex.StartsWith("A55A", StringComparison.OrdinalIgnoreCase);
        bool stamped = hex.Length == FRAME_LENGTH_TIMESTAMPED * 2
            && hex.StartsWith("A55B", StringComparison.OrdinalIgnoreCase);
        if (!legacy && !stamped)
            return false;

        // Decode the full frame
        byte[] frame = HexToBytes(hex);
        if (frame == null)
            return false;

        return TryParseBinaryFrame(frame, out result);
    }

    /// <summary>
    /// Parse a raw binary frame: [0xA5][0x5A][float32 LE].
    /// </summary>
    public static bool TryParseBinaryFrame(byte[] data, out ArmSensorData result)
    {
        result = default;
        if (data == null || data.Length < FRAME_LENGTH)
            return false;

        // Validate header
        bool stamped = data.Length >= FRAME_LENGTH_TIMESTAMPED
            && data[0] == HEADER_0 && data[1] == HEADER_1_TIMESTAMPED;
        if (!stamped && (data[0] != HEADER_0 || data[1] != HEADER_1))
            return false;

        // Extract 4-byte little-endian IEEE-754 float (bytes 2..5)
        float angle;
        if (BitConverter.IsLittleEndian)
        {
            angle = BitConverter.ToSingle(data, 2);
        }
        else
        {
            // Host is big-endian — reverse the 4 float bytes
            byte[] tmp = new byte[4];
            tmp[0] = data[5];
            tmp[1] = data[4];
            tmp[2] = data[3];
            tmp[3] = data[2];
            angle = BitConverter.ToSingle(tmp, 0);
        }

        // Basic sanity: reject NaN / Infinity
        if (float.IsNaN(angle) || float.IsInfinity(angle))
            return false;

        result = new ArmSensorData(angle, 0f, 0f);
        if (stamped)
        {
            result.hasDeviceTime = true;
            result.sequence = (ushort)(data[6] | (data[7] << 8));
            result.deviceTimeMicros = (uint)(data[8] | (data[9] << 8) | (data[10] << 16) | (data[11] << 24));
        }
        return true;
    }

    // ── CSV Parser (legacy) ─────────────────────────────────────

    /// <summary>
    /// Try to parse a CSV-encoded ASCII string from the BLE peripheral.
    /// Matches the Swift SensorDataModel behaviour:
    ///   3 fields → uses field[1] as flexAngle (matches "time, angle_deg, angle_rad").
    ///   2 fields → uses field[0] as flexAngle, field[1] as force.
    ///   1 field  → uses field[0] as flexAngle.
    /// </summary>
    public static bool TryParseCsv(string csv, out ArmSensorData result)
    {
        result = default;
        if (string.IsNullOrWhiteSpace(csv))
            return false;

        string[] parts = csv.Trim().Split(',');

        switch (parts.Length)
        {
            case >= 3:
            {
                if (TryParseFloat(parts[0], out _) &&
                    TryParseFloat(parts[1], out float angleDeg) &&
                    TryParseFloat(parts[2], out _))
                {
                    result = new ArmSensorData(angleDeg, 0f, 0f);
                    return true;
                }
                break;
            }
            case 2:
            {
                if (TryParseFloat(parts[0], out float v0) &&
                    TryParseFloat(parts[1], out float v1))
                {
                    result = new ArmSensorData(v0, v1, 0f);
                    return true;
                }
                break;
            }
            case 1:
            {
                if (TryParseFloat(parts[0], out float angle))
                {
                    result = new ArmSensorData(angle, 0f, 0f);
                    return true;
                }
                break;
            }
        }

        return false;
    }

    /// <summary>
    /// Parse raw bytes received from a BLE characteristic value.
    /// </summary>
    public static bool TryParse(byte[] data, out ArmSensorData result)
    {
        result = default;
        if (data == null || data.Length == 0)
            return false;

        return TryParse(Encoding.UTF8.GetString(data), out result);
    }

    // ── Helpers ──────────────────────────────────────────────────

    private static bool TryParseFloat(string s, out float value)
    {
        return float.TryParse(
            s.Trim(),
            NumberStyles.Float | NumberStyles.AllowLeadingSign,
            CultureInfo.InvariantCulture,
            out value);
    }

    /// <summary>
    /// Convert a hex string (e.g. "A55A41200000") to bytes.
    /// Returns null if the string contains invalid hex characters
    /// or has an odd length.
    /// </summary>
    private static byte[] HexToBytes(string hex)
    {
        if (hex.Length % 2 != 0)
            return null;

        byte[] bytes = new byte[hex.Length / 2];
        for (int i = 0; i < bytes.Length; i++)
        {
            int hi = HexCharToNibble(hex[i * 2]);
            int lo = HexCharToNibble(hex[i * 2 + 1]);
            if (hi < 0 || lo < 0) return null;
            bytes[i] = (byte)((hi << 4) | lo);
        }
        return bytes;
    }

    private static int HexCharToNibble(char c)
    {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        return -1;
    }

    /// <summary>Human-readable description for debug logging.</summary>
    public string LogDescription =>
        string.Format(CultureInfo.InvariantCulture,
            "flex: {0:F1}°, force: {1:F1}N, vel: {2:F1}°/s",
            flexAngle, force, velocity);

    public override string ToString() => LogDescription;

    public bool Equals(ArmSensorData other) =>
        Mathf.Approximately(flexAngle, other.flexAngle) &&
        Mathf.Approximately(force, other.force) &&
        Mathf.Approximately(velocity, other.velocity);

    public override bool Equals(object obj) =>
        obj is ArmSensorData other && Equals(other);

    public override int GetHashCode() =>
        HashCode.Combine(flexAngle, force, velocity);
}
