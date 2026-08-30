using UnityEngine;

/// <summary>Immutable sensor-to-model mapping used by every raw BLE consumer.</summary>
public readonly struct BleMappingParams
{
    public readonly float Multiplier;
    public readonly float Offset;
    public readonly float ManualNudgeDeg;
    public readonly float MinLimitDeg;
    public readonly float MaxLimitDeg;

    public BleMappingParams(float multiplier, float offset, float manualNudgeDeg,
        float minLimitDeg, float maxLimitDeg)
    {
        Multiplier = multiplier;
        Offset = offset;
        ManualNudgeDeg = manualNudgeDeg;
        MinLimitDeg = Mathf.Min(minLimitDeg, maxLimitDeg);
        MaxLimitDeg = Mathf.Max(minLimitDeg, maxLimitDeg);
    }
}

/// <summary>
/// Single raw-BLE to model-space conversion. The unclamped value is used for fitting,
/// residuals, and labels; the clamped value is only a rendering/filter safety rail.
/// </summary>
public static class BleAngleMapping
{
    public static BleMappingParams FromController(TelemetrySplatAvatarController controller)
    {
        if (controller == null)
            return new BleMappingParams(1f, 0f, 0f, float.MinValue, float.MaxValue);

        return new BleMappingParams(
            controller.angleMultiplier,
            controller.angleOffset,
            controller.BleManualOffsetNudgeDeg,
            controller.minAngleLimit,
            controller.maxAngleLimit);
    }

    public static void ToModelSpace(float rawDeg, in BleMappingParams mapping,
        out float modelUnclampedDeg, out float modelClampedDeg)
    {
        modelUnclampedDeg = rawDeg * mapping.Multiplier
            + mapping.Offset
            + mapping.ManualNudgeDeg;
        modelClampedDeg = Mathf.Clamp(
            modelUnclampedDeg, mapping.MinLimitDeg, mapping.MaxLimitDeg);
    }

    public static float ToModelSpaceClamped(float rawDeg, in BleMappingParams mapping)
    {
        ToModelSpace(rawDeg, in mapping, out _, out float clamped);
        return clamped;
    }
}
