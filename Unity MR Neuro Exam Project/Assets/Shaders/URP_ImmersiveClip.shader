Shader "MRNeuro/ImmersiveClip"
{
    Properties
    {
        [MainTexture] _BaseMap("Base Map", 2D) = "white" {}
        [MainColor] _BaseColor("Base Color", Color) = (1,1,1,1)

        [Header(Clip Sphere)]
        _ClipCenter("Clip Center (world)", Vector) = (0,0,0,0)
        _ClipRadius("Clip Radius", Float) = 1.0
        _ClipFadeWidth("Fade Width", Float) = 0.5

        [HideInInspector] _Surface("", Float) = 1.0
        [HideInInspector] _Blend("", Float) = 0.0
        [HideInInspector] _AlphaClip("", Float) = 0.0
        [HideInInspector] _SrcBlend("", Float) = 1.0
        [HideInInspector] _DstBlend("", Float) = 0.0
        [HideInInspector] _ZWrite("", Float) = 0.0
        [HideInInspector] _Cull("", Float) = 2.0
    }

    SubShader
    {
        // Ordinary transparent blending, restored deliberately: the clip-sphere fade band is
        // a real alpha gradient and neither an opaque queue nor alpha-to-coverage can
        // reproduce it (the former makes the band occlude the background it is supposed to
        // fade into; the latter quantises it to MSAA sample count).
        //
        // What keeps this from painting over the Gaussian splats is NOT the queue -- it is
        // the LightMode tag below. "ImmersiveClip" is not a pass URP's built-in opaque or
        // transparent passes know about, so URP never draws this material on its own.
        // Instead the ImmersiveClipRenderFeature on each renderer draws it at
        // RenderPassEvent.AfterRenderingSkybox (400), which is strictly before
        // GaussianSplatURPFeature's BeforeRenderingTransparents (450). That lands the
        // environment after the skybox/background it blends against but before the splat
        // composite, so the gradient is exact and the splats are no longer overpainted.
        //
        // Keep these two facts in sync: if the LightMode tag is renamed, update the
        // feature's Pass Names filter, or this material stops rendering entirely.
        Tags
        {
            "RenderType" = "Transparent"
            "Queue" = "Transparent"
            "RenderPipeline" = "UniversalPipeline"
        }
        LOD 100

        // ZWrite On is what lets the splat pass occlude splats that are genuinely behind
        // this surface: the feature above runs before the splat pass, so this depth is
        // already in the buffer the splat pass tests against on the mono path.
        Blend SrcAlpha OneMinusSrcAlpha
        ZWrite On
        Cull Off

        Pass
        {
            Name "ForwardLit"
            Tags { "LightMode" = "ImmersiveClip" }

            HLSLPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            #pragma target 2.0

            #pragma multi_compile _ _MAIN_LIGHT_SHADOWS _MAIN_LIGHT_SHADOWS_CASCADE _MAIN_LIGHT_SHADOWS_SCREEN
            #pragma multi_compile _ _SHADOWS_SOFT
            #pragma multi_compile _ _ADDITIONAL_LIGHTS_VERTEX _ADDITIONAL_LIGHTS
            #pragma multi_compile _ _ADDITIONAL_LIGHT_SHADOWS

            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Core.hlsl"
            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/SurfaceData.hlsl"
            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Lighting.hlsl"

            struct Attributes
            {
                float4 positionOS : POSITION;
                float3 normalOS   : NORMAL;
                float2 uv         : TEXCOORD0;
            };

            struct Varyings
            {
                float4 positionCS : SV_POSITION;
                float3 worldPos   : TEXCOORD0;
                float3 worldNormal : TEXCOORD1;
                float2 uv         : TEXCOORD2;
            };

            TEXTURE2D(_BaseMap);
            SAMPLER(sampler_BaseMap);

            CBUFFER_START(UnityPerMaterial)
            float4 _BaseMap_ST;
            half4  _BaseColor;
            float3 _ClipCenter;
            float  _ClipRadius;
            float  _ClipFadeWidth;
            CBUFFER_END

            Varyings vert(Attributes input)
            {
                Varyings output;
                VertexPositionInputs posInputs = GetVertexPositionInputs(input.positionOS);
                VertexNormalInputs normInputs = GetVertexNormalInputs(input.normalOS);

                output.positionCS  = posInputs.positionCS;
                output.worldPos    = posInputs.positionWS;
                output.worldNormal = normInputs.normalWS;
                output.uv          = TRANSFORM_TEX(input.uv, _BaseMap);
                return output;
            }

            half4 frag(Varyings input, bool isFrontFace : SV_IsFrontFace) : SV_Target
            {
                // Sample base texture
                half4 color = SAMPLE_TEXTURE2D(_BaseMap, sampler_BaseMap, input.uv) * _BaseColor;

                // --- Clip sphere gradient fade ---
                float3 dir = input.worldPos - _ClipCenter;
                float dist = length(dir);
                // distToSurface: positive inside sphere, negative outside
                float distToSurface = _ClipRadius - dist;
                // fadeFactor: 1 = fully visible (inside), 0 = fully transparent (outside fade band)
                float fadeFactor = saturate(distToSurface / max(_ClipFadeWidth, 0.001));
                color.a *= fadeFactor;
                clip(color.a - 0.001);

                float3 N = normalize(input.worldNormal) * (isFrontFace ? 1.0 : -1.0);

                // --- Main Light ---
                #ifdef _MAIN_LIGHT_SHADOWS
                Light mainLight = GetMainLight(TransformWorldToShadowCoord(input.worldPos));
                #else
                Light mainLight = GetMainLight();
                #endif

                float3 L = normalize(mainLight.direction);
                float NdotL = saturate(dot(N, L));
                half3 lighting = mainLight.color * NdotL;

                // --- Additional Lights (Point/Spot) ---
                #if defined(_ADDITIONAL_LIGHTS) || defined(_ADDITIONAL_LIGHTS_VERTEX)
                int additionalLightsCount = GetAdditionalLightsCount();
                for (int i = 0; i < additionalLightsCount; ++i)
                {
                    Light light = GetAdditionalLight(i, input.worldPos);
                    float3 additionalL = normalize(light.direction);
                    float additionalNdotL = saturate(dot(N, additionalL));
                    lighting += light.color * (additionalNdotL * light.distanceAttenuation * light.shadowAttenuation);
                }
                #endif

                half3 ambient = SampleSH(N);
                half3 diffuse = (ambient + lighting) * color.rgb;
                half3 finalColor = diffuse;

                return half4(finalColor, color.a);
            }
            ENDHLSL
        }
    }
    FallBack "Hidden/Universal Render Pipeline/FallbackError"
}
