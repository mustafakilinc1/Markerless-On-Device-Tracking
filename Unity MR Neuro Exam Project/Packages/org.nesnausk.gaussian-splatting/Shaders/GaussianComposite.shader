// SPDX-License-Identifier: MIT
Shader "Hidden/Gaussian Splatting/Composite"
{
    SubShader
    {
        Tags { "RenderType" = "Opaque" "RenderPipeline" = "UniversalPipeline"}
        Pass
        {
            Name "GaussianComposite"
            ZWrite Off
            ZTest Always
            Cull Off
            // Premultiplied-alpha "over": the fragment emits an already-premultiplied colour.
            Blend One OneMinusSrcAlpha

            HLSLPROGRAM
            #pragma vertex Vert
            #pragma fragment frag
            #pragma require compute
            #pragma use_dxc
            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Core.hlsl"
            #include "Packages/com.unity.render-pipelines.core/ShaderLibrary/Color.hlsl"
            #include "Packages/com.unity.render-pipelines.core/Runtime/Utilities/Blit.hlsl"

            TEXTURE2D(_GaussianSplatRT);
            SAMPLER(sampler_GaussianSplatRT);
            float _SplatFlipY;

            half4 frag (Varyings input) : SV_Target
            {
                UNITY_SETUP_STEREO_EYE_INDEX_POST_VERTEX(input);

                float2 uv = input.texcoord;
                #if UNITY_UV_STARTS_AT_TOP
                if (_SplatFlipY > 0.5)
                {
                    if (_BlitScaleBias.y > 0.0)
                        uv.y = 1.0 - uv.y;
                }
                #endif

                // In stereo the C# side runs this composite once per eye, binding that
                // eye's splat RT to _GaussianSplatRT and targeting the matching slice of
                // the SPI array target. Branching on unity_StereoEyeIndex here does not
                // work: Blitter draws a single non-instanced triangle, so the eye index
                // is always 0 and both eyes would receive the left eye's splats.
                half4 col = SAMPLE_TEXTURE2D(_GaussianSplatRT, sampler_GaussianSplatRT, uv);

                // 3DGS SH colours are sRGB-encoded (training compares SH*0.282+0.5 directly
                // against sRGB photos), and the splat buffer accumulates them in that space:
                //     C = sum(c_i * a_i * T_i),  A = 1 - prod(1 - a_i)
                // The reference 3DGS result over a background B is, in DISPLAY space,
                //     out = C + (1 - A) * B
                //
                // Un-premultiplying first and re-multiplying after the transfer function --
                // SRGBToLinear(C/A) * A -- is NOT the same thing whenever A < 1, because the
                // transfer function is non-linear. Measured against a CPU reference: a splat
                // of colour 1.0 at coverage 0.5 came out at 0.735 instead of 0.500, and 0.25
                // coverage gave 0.537 instead of 0.250. That error lands on every silhouette
                // edge, which is what makes composited splats need "alpha edge cleanup".
                //
                // Converting the PREMULTIPLIED value and using premultiplied-alpha blending
                // (Blend One OneMinusSrcAlpha) reproduces 3DGS exactly over a black
                // background -- the dataset-generation case -- and degrades gracefully to the
                // standard "over" operator against arbitrary scene content.
                half3 rgb = col.rgb;
                #if !UNITY_COLORSPACE_GAMMA
                rgb = SRGBToLinear(rgb);
                #endif

                return half4(rgb, col.a);
            }
            ENDHLSL
        }
    }
}
