/// <summary>Experimenter-controlled acoustic condition (logged per trial; not a participant setting).</summary>
public enum SoundCondition
{
    /// <summary>No synthesized sound at all (robot audible).</summary>
    Off = 0,
    /// <summary>Patient physiology and room ambience (scaled by immersion level).</summary>
    Ambient = 1,
    /// <summary>Ambient plus the adaptive robot-noise masker bed.</summary>
    AmbientMasking = 2,
}
