using UnityEngine;

/// <summary>
/// Common interface for 3DGS splat model offset controllers.
/// </summary>
public interface ISplatOffsetController
{
    Vector3 PositionOffset { get; set; }
    Vector3 RotationOffset { get; set; }
    void ApplyOffset();
    void SaveCalibration();
    void ResetOffsets();
}
