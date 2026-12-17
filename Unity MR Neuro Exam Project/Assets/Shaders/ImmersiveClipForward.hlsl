#pragma target 4.5 // SV_Coverage for avatar opacity
#pragma vertex ImmersiveLitVertex
#pragma fragment ImmersiveLitFragment

// Material keywords (set by the URP/Lit material the asset was converted from)
#pragma shader_feature_local _NORMALMAP
#pragma shader_feature_local _PARALLAXMAP
#pragma shader_feature_local _RECEIVE_SHADOWS_OFF
#pragma shader_feature_local _ _DETAIL_MULX2 _DETAIL_SCALED
#pragma shader_feature_local_fragment _ALPHATEST_ON
#pragma shader_feature_local_fragment _EMISSION
#pragma shader_feature_local_fragment _METALLICSPECGLOSSMAP
#pragma shader_feature_local_fragment _SMOOTHNESS_TEXTURE_ALBEDO_CHANNEL_A
#pragma shader_feature_local_fragment _OCCLUSIONMAP
#pragma shader_feature_local_fragment _SPECULARHIGHLIGHTS_OFF
#pragma shader_feature_local_fragment _ENVIRONMENTREFLECTIONS_OFF
#pragma shader_feature_local_fragment _SPECULAR_SETUP
// Global whole-surface fade instead of the sphere (virtual patient fade copies)
#pragma shader_feature_local_fragment _MRNEURO_SURFACE_FADE
#pragma shader_feature_local _MRNEURO_ROOM_LIGHTMAP

// Universal Pipeline keywords (same set as URP/Lit's forward pass)
#pragma multi_compile _ _MAIN_LIGHT_SHADOWS _MAIN_LIGHT_SHADOWS_CASCADE _MAIN_LIGHT_SHADOWS_SCREEN
#pragma multi_compile _ _ADDITIONAL_LIGHTS_VERTEX _ADDITIONAL_LIGHTS
#pragma multi_compile _ EVALUATE_SH_MIXED EVALUATE_SH_VERTEX
#pragma multi_compile_fragment _ _ADDITIONAL_LIGHT_SHADOWS
#pragma multi_compile_fragment _ _REFLECTION_PROBE_BLENDING
#pragma multi_compile_fragment _ _REFLECTION_PROBE_BOX_PROJECTION
#pragma multi_compile_fragment _ _REFLECTION_PROBE_ATLAS
#pragma multi_compile_fragment _ _SHADOWS_SOFT _SHADOWS_SOFT_LOW _SHADOWS_SOFT_MEDIUM _SHADOWS_SOFT_HIGH
#pragma multi_compile_fragment _ _SCREEN_SPACE_OCCLUSION
#pragma multi_compile_fragment _ _LIGHT_COOKIES
#pragma multi_compile _ _LIGHT_LAYERS
#pragma multi_compile _ _CLUSTER_LIGHT_LOOP
#include_with_pragmas "Packages/com.unity.render-pipelines.core/ShaderLibrary/FoveatedRenderingKeywords.hlsl"
#include_with_pragmas "Packages/com.unity.render-pipelines.universal/ShaderLibrary/RenderingLayers.hlsl"
#if defined(MRNEURO_FADE_BAND)
    #undef _WRITE_RENDERING_LAYERS
#endif

// Unity defined keywords
#pragma multi_compile _ LIGHTMAP_SHADOW_MIXING
#pragma multi_compile _ SHADOWS_SHADOWMASK
#pragma multi_compile _ DIRLIGHTMAP_COMBINED
#pragma multi_compile _ LIGHTMAP_ON
#pragma multi_compile _ DYNAMICLIGHTMAP_ON
#pragma multi_compile _ USE_LEGACY_LIGHTMAPS
#include_with_pragmas "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Fog.hlsl"
#include_with_pragmas "Packages/com.unity.render-pipelines.universal/ShaderLibrary/ProbeVolumeVariants.hlsl"

// GPU Instancing
#pragma multi_compile_instancing
#pragma instancing_options renderinglayer
#include_with_pragmas "Packages/com.unity.render-pipelines.universal/ShaderLibrary/DOTS.hlsl"

// The exam room carries its atlas coordinates with the moving geometry.
#if defined(_MRNEURO_ROOM_LIGHTMAP) && !defined(LIGHTMAP_ON)
    #define LIGHTMAP_ON 1
#endif

#include "Packages/com.unity.render-pipelines.universal/Shaders/LitInput.hlsl"
#include "Packages/com.unity.render-pipelines.universal/Shaders/LitForwardPass.hlsl"
#include "ImmersiveClip.hlsl"

#if defined(_MRNEURO_ROOM_LIGHTMAP)
TEXTURE2D(_RoomLightmap);
SAMPLER(sampler_RoomLightmap);
#endif

Varyings ImmersiveLitVertex(Attributes input)
{
    Varyings output = LitPassVertex(input);
    #if defined(_MRNEURO_ROOM_LIGHTMAP)
        output.staticLightmapUV = input.staticLightmapUV;
    #endif
    return output;
}

void ImmersiveLitFragment(
    Varyings input
    , out half4 outColor : SV_Target0
#if defined(_MRNEURO_SURFACE_FADE)
    , out uint outCoverage : SV_Coverage
#endif
#ifdef _WRITE_RENDERING_LAYERS
    , out uint outRenderingLayers : SV_Target1
#endif
)
{
    half fade = ImmersiveSurfaceFade(input.positionWS);
    #if defined(MRNEURO_FADE_BAND)
        #if defined(_MRNEURO_SURFACE_FADE)
            clip(-1);
        #else
            clip(fade - kImmersiveMinimumOpacity);
            if (fade >= kImmersiveOpaqueOpacity)
                discard;
        #endif
    #endif

    #if defined(_MRNEURO_SURFACE_FADE)
        outCoverage = ImmersiveClipCoverage(fade, input.positionCS.xy);
        if (outCoverage == 0)
            discard;
    #elif !defined(MRNEURO_FADE_BAND)
        clip(fade - kImmersiveOpaqueOpacity);
    #endif

    #if defined(_MRNEURO_ROOM_LIGHTMAP)
        UNITY_SETUP_INSTANCE_ID(input);
        UNITY_SETUP_STEREO_EYE_INDEX_POST_VERTEX(input);
        SurfaceData surface;
        InitializeStandardLitSurfaceData(input.uv, surface);
        InputData inputData;
        InitializeInputData(input, surface.normalTS, inputData);
        half4 lightmap = SAMPLE_TEXTURE2D(_RoomLightmap, sampler_RoomLightmap, input.staticLightmapUV);
        inputData.bakedGI = DecodeLightmap(lightmap,
            half4(LIGHTMAP_HDR_MULTIPLIER, LIGHTMAP_HDR_EXPONENT, 0, 0));
        inputData.shadowMask = 1;
        outColor = UniversalFragmentPBR(inputData, surface);
        outColor.rgb = MixFog(outColor.rgb, inputData.fogCoord);
        #ifdef _WRITE_RENDERING_LAYERS
        outRenderingLayers = EncodeMeshRenderingLayer();
        #endif
    #else
        LitPassFragment(input, outColor
#ifdef _WRITE_RENDERING_LAYERS
            , outRenderingLayers
#endif
        );
    #endif
    #if defined(MRNEURO_FADE_BAND)
        outColor = half4(outColor.rgb * fade, fade);
    #else
        outColor.a = 1;
    #endif
}
