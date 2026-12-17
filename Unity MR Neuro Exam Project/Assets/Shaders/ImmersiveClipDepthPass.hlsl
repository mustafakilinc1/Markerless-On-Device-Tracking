#ifndef MRNEURO_IMMERSIVE_CLIP_DEPTH_PASS_INCLUDED
#define MRNEURO_IMMERSIVE_CLIP_DEPTH_PASS_INCLUDED

// The translucent sphere band must stay out of the depth prepass and shadow maps. With
// MRNEURO_FADE_BAND defined this is instead the band's own depth pre-pass (only band fragments).

#include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Core.hlsl"
#include "ImmersiveClip.hlsl"

#ifdef IMMERSIVE_SHADOW_CASTER
#include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Shadows.hlsl"
float3 _LightDirection;
float3 _LightPosition;
#endif

struct ImmersiveDepthAttributes
{
    float4 positionOS : POSITION;
    float3 normalOS   : NORMAL;
    float2 texcoord   : TEXCOORD0;
    UNITY_VERTEX_INPUT_INSTANCE_ID
};

struct ImmersiveDepthVaryings
{
    float4 positionCS : SV_POSITION;
    float2 uv         : TEXCOORD0;
    float3 positionWS : TEXCOORD1;
    UNITY_VERTEX_INPUT_INSTANCE_ID
    UNITY_VERTEX_OUTPUT_STEREO
};

ImmersiveDepthVaryings ImmersiveDepthVertex(ImmersiveDepthAttributes input)
{
    ImmersiveDepthVaryings output = (ImmersiveDepthVaryings)0;
    UNITY_SETUP_INSTANCE_ID(input);
    UNITY_TRANSFER_INSTANCE_ID(input, output);
    UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(output);

    output.positionWS = TransformObjectToWorld(input.positionOS.xyz);
    output.positionCS = TransformWorldToHClip(output.positionWS);
    output.uv = TRANSFORM_TEX(input.texcoord, _BaseMap);
    return output;
}

#ifdef IMMERSIVE_SHADOW_CASTER
// Same biasing and near-plane clamping as URP's ShadowCasterPass.
ImmersiveDepthVaryings ImmersiveShadowVertex(ImmersiveDepthAttributes input)
{
    ImmersiveDepthVaryings output = (ImmersiveDepthVaryings)0;
    UNITY_SETUP_INSTANCE_ID(input);
    UNITY_TRANSFER_INSTANCE_ID(input, output);

    float3 positionWS = TransformObjectToWorld(input.positionOS.xyz);
    float3 normalWS = TransformObjectToWorldNormal(input.normalOS);
#if _CASTING_PUNCTUAL_LIGHT_SHADOW
    float3 lightDirectionWS = normalize(_LightPosition - positionWS);
#else
    float3 lightDirectionWS = _LightDirection;
#endif
    float4 positionCS = TransformWorldToHClip(ApplyShadowBias(positionWS, normalWS, lightDirectionWS));
#if UNITY_REVERSED_Z
    positionCS.z = min(positionCS.z, UNITY_NEAR_CLIP_VALUE);
#else
    positionCS.z = max(positionCS.z, UNITY_NEAR_CLIP_VALUE);
#endif

    output.positionCS = positionCS;
    output.positionWS = positionWS;
    output.uv = TRANSFORM_TEX(input.texcoord, _BaseMap);
    return output;
}
#endif

half ImmersiveDepthFragment(ImmersiveDepthVaryings input
#if defined(_MRNEURO_SURFACE_FADE)
    , out uint outCoverage : SV_Coverage
#endif
) : SV_Target
{
    UNITY_SETUP_INSTANCE_ID(input);
    UNITY_SETUP_STEREO_EYE_INDEX_POST_VERTEX(input);

    half fade = ImmersiveSurfaceFade(input.positionWS);
#if defined(MRNEURO_FADE_BAND)
    // Band depth pre-pass: exactly the fragments the band colour pass blends, so that pass
    // (ZTest LEqual) keeps only the nearest band surface per pixel instead of stacking every
    // back/interior face of a faded object.
    #if defined(_MRNEURO_SURFACE_FADE)
        outCoverage = 0;
        clip(-1);
    #else
        clip(fade - kImmersiveMinimumOpacity);
        if (fade >= kImmersiveOpaqueOpacity)
            discard;
    #endif
#elif defined(_MRNEURO_SURFACE_FADE)
    outCoverage = ImmersiveClipCoverage(fade, input.positionCS.xy);
    if (outCoverage == 0)
        discard;
#else
    clip(fade - kImmersiveOpaqueOpacity);
#endif

    Alpha(SampleAlbedoAlpha(input.uv, TEXTURE2D_ARGS(_BaseMap, sampler_BaseMap)).a, _BaseColor, _Cutoff);
    return input.positionCS.z;
}

#endif // MRNEURO_IMMERSIVE_CLIP_DEPTH_PASS_INCLUDED
