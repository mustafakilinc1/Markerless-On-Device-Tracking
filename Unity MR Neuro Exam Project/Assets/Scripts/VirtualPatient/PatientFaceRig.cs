using System.Collections.Generic;
using UnityEngine;

/// <summary>
/// Facial expression channels for the virtual patient, bound to whatever blend shapes the
/// avatar actually has.
///
/// <para>Each channel lists alternatives in priority order: the Character Creator 4 expression
/// shapes first, then the visemes every CC export carries. The first alternative found on any
/// SkinnedMeshRenderer under the avatar wins, and every renderer carrying those shapes is driven
/// (CC splits lashes, brows and teeth into their own meshes with matching shapes).</para>
///
/// <para>The patient (CC_Avatar2) was exported with visemes only; Tools > Virtual Patient >
/// Transfer CC Face Rig gives it the CC expression shapes. Without that, Smile and LipsParted fall
/// back to V_Wide / V_Open and the other channels are unavailable. <see cref="Describe"/> logs which
/// binding each channel got.</para>
/// </summary>
public sealed class PatientFaceRig
{
    /// <summary>Look*: the lids following the eyes (CC's Eye_*_Look_* shapes; the eyeballs are bones).</summary>
    public enum Channel { Blink, Smile, BrowRaise, LipsParted, EyeWide, LookLeft, LookRight, LookUp, LookDown }

    private static readonly int ChannelCount = System.Enum.GetValues(typeof(Channel)).Length;

    /// <summary>Share of Jaw_Open in LipsParted; the jaw bone opens by the same share.</summary>
    public const float LipsPartedJawShare = 0.25f;

    /// <summary>Eye rotation (degrees) at which a lid-follow shape is fully on.</summary>
    private const float LookRangeDeg = 30f;

    private readonly struct Shape
    {
        public readonly string name;
        public readonly float scale;
        public Shape(string name, float scale = 1f) { this.name = name; this.scale = scale; }
    }

    private readonly struct Binding
    {
        public readonly SkinnedMeshRenderer renderer;
        public readonly int index;
        public readonly float scale;
        public Binding(SkinnedMeshRenderer renderer, int index, float scale)
        { this.renderer = renderer; this.index = index; this.scale = scale; }
    }

    // CC_Avatar2's visemes are small (V_Wide moves the lips ≤ 6 mm at 100, V_Lip_Open ≤ 5 mm),
    // so the fallbacks run at full scale. V_Open at ~35 reads as lips apart with the teeth showing.
    private static readonly Shape[][][] Alternatives =
    {
        // Blink
        new[] { new[] { new Shape("Eye_Blink_L"), new Shape("Eye_Blink_R") },
                new[] { new Shape("eyeBlinkLeft"), new Shape("eyeBlinkRight") } },
        // Smile
        new[] { new[] { new Shape("Mouth_Smile_L"), new Shape("Mouth_Smile_R"),
                        new Shape("Cheek_Raise_L", 0.5f), new Shape("Cheek_Raise_R", 0.5f) },
                new[] { new Shape("mouthSmileLeft"), new Shape("mouthSmileRight") },
                new[] { new Shape("V_Wide") } },
        // BrowRaise
        new[] { new[] { new Shape("Brow_Raise_Inner_L"), new Shape("Brow_Raise_Inner_R"),
                        new Shape("Brow_Raise_Outer_L", 0.6f), new Shape("Brow_Raise_Outer_R", 0.6f) },
                new[] { new Shape("browInnerUp") } },
        // LipsParted
        new[] { new[] { new Shape("Mouth_Drop_Lower", 0.6f), new Shape("Jaw_Open", LipsPartedJawShare) },
                new[] { new Shape("V_Open"), new Shape("V_Lip_Open") } },
        // EyeWide
        new[] { new[] { new Shape("Eye_Wide_L"), new Shape("Eye_Wide_R") },
                new[] { new Shape("eyeWideLeft"), new Shape("eyeWideRight") } },
        // LookLeft / LookRight / LookUp / LookDown (the patient's left/right)
        new[] { new[] { new Shape("Eye_L_Look_L"), new Shape("Eye_R_Look_L") } },
        new[] { new[] { new Shape("Eye_L_Look_R"), new Shape("Eye_R_Look_R") } },
        new[] { new[] { new Shape("Eye_L_Look_Up"), new Shape("Eye_R_Look_Up") } },
        new[] { new[] { new Shape("Eye_L_Look_Down"), new Shape("Eye_R_Look_Down") } },
    };

    private readonly List<Binding>[] _bindings = new List<Binding>[ChannelCount];
    private readonly string[] _bound = new string[ChannelCount];
    private readonly float[] _applied = new float[ChannelCount];

    public PatientFaceRig(Transform avatarRoot)
    {
        SkinnedMeshRenderer[] renderers = avatarRoot.GetComponentsInChildren<SkinnedMeshRenderer>(true);
        for (int c = 0; c < ChannelCount; c++)
        {
            _bindings[c] = new List<Binding>();
            _applied[c] = -1f;
            foreach (Shape[] alternative in Alternatives[c])
            {
                foreach (SkinnedMeshRenderer r in renderers)
                {
                    Mesh mesh = r.sharedMesh;
                    if (mesh == null) continue;
                    foreach (Shape shape in alternative)
                    {
                        int index = mesh.GetBlendShapeIndex(shape.name);
                        if (index >= 0) _bindings[c].Add(new Binding(r, index, shape.scale));
                    }
                }
                if (_bindings[c].Count == 0) continue;
                _bound[c] = string.Join("+", System.Array.ConvertAll(alternative, s => s.name));
                break;
            }
        }
    }

    public bool Has(Channel channel) => _bindings[(int)channel].Count > 0;

    /// <summary>Sets a channel's weight (0-1). Writes only when the value changes.</summary>
    public void Set(Channel channel, float weight)
    {
        int c = (int)channel;
        weight = Mathf.Clamp01(weight);
        if (Mathf.Abs(weight - _applied[c]) < 1e-3f) return;
        _applied[c] = weight;
        foreach (Binding b in _bindings[c])
            if (b.renderer != null) b.renderer.SetBlendShapeWeight(b.index, 100f * weight * b.scale);
    }

    /// <summary>Lids follow the eyes: yaw + = the patient's right, pitch + = down (degrees).</summary>
    public void SetGaze(float yawDeg, float pitchDeg)
    {
        Set(Channel.LookRight, yawDeg / LookRangeDeg);
        Set(Channel.LookLeft, -yawDeg / LookRangeDeg);
        Set(Channel.LookDown, pitchDeg / LookRangeDeg);
        Set(Channel.LookUp, -pitchDeg / LookRangeDeg);
    }

    public void ResetAll()
    {
        for (int c = 0; c < ChannelCount; c++) Set((Channel)c, 0f);
    }

    public string Describe()
    {
        var parts = new string[ChannelCount];
        for (int c = 0; c < ChannelCount; c++)
            parts[c] = $"{(Channel)c}={(_bound[c] ?? "none")}";
        return string.Join(", ", parts);
    }
}
