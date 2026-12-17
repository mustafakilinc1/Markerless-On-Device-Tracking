#ifndef MRNEURO_IMMERSIVE_CLIP_INCLUDED
#define MRNEURO_IMMERSIVE_CLIP_INCLUDED

// Clip sphere, set globally by ImmersiveModeController rather than per material, so moving it
// never writes to material assets and every immersive material follows the same sphere.
// xyz = centre (world), w = radius. A radius <= 0 disables clipping: in a scene without the
// controller the environment shows unclipped instead of vanishing.
float4 _ImmersiveClipSphere;
float _ImmersiveClipFadeWidth;

// Whole-surface opacity for materials with _MRNEURO_SURFACE_FADE (the virtual patient's fade
// copies), set globally by AvatarVisibilityToggle. Those materials ignore the sphere: the
// avatar's own materials are never clipped, so its faded copies must not be either.
float _MRNeuroSurfaceFade;

// The spherical edge eases to transparent over the band just inside the boundary.
half ImmersiveClipFade(float3 positionWS)
{
    if (_ImmersiveClipSphere.w <= 0)
        return 1;
    float dist = distance(positionWS, _ImmersiveClipSphere.xyz);
    return smoothstep(0, max(_ImmersiveClipFadeWidth, 0.001), _ImmersiveClipSphere.w - dist);
}

half ImmersiveSurfaceFade(float3 positionWS)
{
#if defined(_MRNEURO_SURFACE_FADE)
    return saturate((half)_MRNeuroSurfaceFade);
#else
    return ImmersiveClipFade(positionWS);
#endif
}

static const half kImmersiveMinimumOpacity = 0.0001h;
static const half kImmersiveOpaqueOpacity = 0.999h;

#if defined(_MRNEURO_SURFACE_FADE)
// Order-independent avatar opacity: output a sample mask that covers a
// fade-proportional share of the MSAA samples. With 4x MSAA the resolve averages covered and
// uncovered samples, which is exactly premultiplied "over" -- colour AND alpha -- against
// whatever is behind, including the cleared alpha that lets passthrough show. No sorting, full
// depth writes, and the band never goes through blending.
//
// Sample k of a pixel is covered when fade > (level_k + b) / 4, where the four samples take
// the four levels in a per-pixel rotation and b is a per-pixel sub-step, both taken from one
// 4x4 Bayer value v (level_0 + b == 4v). So a 4x target covers ~fade*4 samples with dithered
// rounding (16 steps per 4x4 block), and sample 0 alone -- all a single-sample target such as
// the editor view or a shadow map has -- is covered exactly when fade > v: an ordered dither.
uint ImmersiveClipCoverage(half fade, float2 positionSS)
{
    if (fade >= 1)
        return 0xFFFFFFFF;
    if (fade <= 0)
        return 0;

    static const float kBayer4x4[16] =
    {
         0.0 / 16,  8.0 / 16,  2.0 / 16, 10.0 / 16,
        12.0 / 16,  4.0 / 16, 14.0 / 16,  6.0 / 16,
         3.0 / 16, 11.0 / 16,  1.0 / 16,  9.0 / 16,
        15.0 / 16,  7.0 / 16, 13.0 / 16,  5.0 / 16,
    };
    uint2 p = (uint2)positionSS & 3;
    float v = kBayer4x4[p.y * 4 + p.x];
    uint firstLevel = (uint)(v * 4.0);
    float subStep = frac(v * 4.0);
    float scaledFade = fade * 4.0 - subStep;

    uint mask = 0;
    [unroll]
    for (uint k = 0; k < 4; ++k)
    {
        uint level = (firstLevel + k) & 3u;
        if (scaledFade > (float)level)
            mask |= 1u << k;
    }
    return mask;
}
#endif

#endif // MRNEURO_IMMERSIVE_CLIP_INCLUDED
