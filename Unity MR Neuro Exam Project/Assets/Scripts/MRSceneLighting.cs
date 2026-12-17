using UnityEngine;
using UnityEngine.Rendering;

/// <summary>
/// Soft, mostly-ambient lighting for the MR scene: a bright flat ambient term plus a weak key
/// light (a separate directional Light, intensity set on that Light), so Lit materials keep
/// their normal-map and specular detail without the unlit sides going dark.
///
/// The scene has no baked lighting data, so the ambient probe is set explicitly at runtime
/// instead of relying on the player to derive it from the Lighting settings. The Editor
/// evaluates those live, which is why Lit objects looked fine there but black on the headset.
/// </summary>
public class MRSceneLighting : MonoBehaviour
{
    [Tooltip("Ambient (fill) colour. It lights every surface evenly from all directions, so raising it lifts the dark sides.")]
    [SerializeField] private Color ambientColor = Color.white;

    [Tooltip("Ambient brightness. With the key light at ~0.35 the side facing away from it stays at about two thirds of the lit side.")]
    [Range(0f, 2f)]
    [SerializeField] private float ambientIntensity = 0.75f;

    private void OnEnable() => Apply();

#if UNITY_EDITOR
    // Live tuning in Play mode only; touching RenderSettings in edit mode would dirty the scene.
    private void OnValidate()
    {
        if (Application.isPlaying && isActiveAndEnabled) Apply();
    }
#endif

    private void Apply()
    {
        Color linear = ambientColor.linear * ambientIntensity;
        RenderSettings.ambientMode = AmbientMode.Flat;
        RenderSettings.ambientLight = linear.gamma;

        var probe = new SphericalHarmonicsL2();
        probe.AddAmbientLight(linear);
        RenderSettings.ambientProbe = probe;
    }
}
