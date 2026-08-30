using UnityEngine;

/// <summary>
/// Optional companion to ISplatOffsetController for controllers that also expose a scale
/// modifier. Kept separate so controllers that must not be scalable (e.g. the forearm,
/// whose size is fixed) don't need a no-op implementation.
/// </summary>
public interface IScalableSplatOffsetController
{
    float ScaleOffset { get; set; }
}
