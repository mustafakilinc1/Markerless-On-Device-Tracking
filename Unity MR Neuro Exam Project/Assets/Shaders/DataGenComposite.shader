Shader "Hidden/DataGenComposite"
{
    // GPU composite + crop + resize in one Blit.
    // Samples the splat render texture, composites over a background texture
    // (or solid color fallback), crops to a sub-region, resizes to output,
    // and applies optional V-flip / H-mirror.
    //
    // Quality-equivalent to the CPU path: bilinear GPU sampling replaces
    // bilinear CPU sampling.
    Properties
    {
        _MainTex ("Splat RT", 2D) = "white" {}
        _BgTex  ("Background", 2D) = "white" {}
    }

    SubShader
    {
        Tags { "RenderType"="Opaque" }
        LOD 100

        Pass
        {
            Name "Composite"
            ZTest Always
            ZWrite Off
            Cull Off

            HLSLPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            #include "UnityCG.cginc"

            sampler2D _MainTex;
            float4    _MainTex_ST;
            sampler2D _BgTex;
            float4    _BgTex_ST;
            float4    _BgTex_TexelSize; // (1/w, 1/h, w, h)
            float4    _BgColor;      // solid fallback colour (RGB + useTexture flag in .a: >0.5 = use _BgTex)
            float2    _CropOffset;   // (u0, v0) in normalized source UV [0,1]
            float2    _CropScale;    // (uw, vw) in normalized source UV
            float     _FlipV;        // 1 = flip V, 0 = passthrough
            float     _MirrorH;      // 1 = mirror horizontally, 0 = passthrough
            float     _AlignedReference; // 1 = _BgTex is the paired full-frame capture
            float     _ReferenceRelightStrength;
            float     _ReferenceChromaStrength;
            float     _ReferenceBlurPixels;
            float2    _ReferenceGainRange;
            float     _MaskOnly;      // 1 = output cropped splat alpha as grayscale

            struct appdata
            {
                float4 vertex : POSITION;
                float2 uv     : TEXCOORD0;
            };

            struct v2f
            {
                float4 pos : SV_POSITION;
                float2 uv  : TEXCOORD0;
            };

            v2f vert(appdata v)
            {
                v2f o;
                o.pos = UnityObjectToClipPos(v.vertex);
                o.uv  = v.uv;
                return o;
            }

            // Center-square UVs: aspect-ratio-preserving map for the background
            // so it fills the output without stretching, matching the CPU
            // CenterSquareResize behaviour.
            float2 CenterSquareUV(float2 uv, float bgAspect, float outAspect)
            {
                if (bgAspect >= outAspect)
                {
                    // background is wider — crop sides
                    float visW = outAspect / bgAspect;
                    float uOff  = (1.0 - visW) * 0.5;
                    return float2(uOff + uv.x * visW, uv.y);
                }
                else
                {
                    // background is taller — crop top/bottom
                    float visH = bgAspect / outAspect;
                    float vOff  = (1.0 - visH) * 0.5;
                    return float2(uv.x, vOff + uv.y * visH);
                }
            }

            half4 frag(v2f i) : SV_Target
            {
                // i.uv is in [0,1] on the target RT — map to source crop region
                float2 srcUV = _CropOffset + i.uv * _CropScale;

                // H-mirror (for domain randomization)
                if (_MirrorH > 0.5)
                    srcUV.x = 1.0 - srcUV.x;

                srcUV = clamp(srcUV, 0.0, 0.9999);

                // Direct3D render textures are vertically inverted relative to
                // WorldToScreenPoint and loaded background images. Flip only the splat
                // layer; flipping the paired real frame would destroy crop parity.
                float2 splatUV = srcUV;
                if (_FlipV > 0.5)
                    splatUV.y = 1.0 - splatUV.y;

                // Sample splat render (has alpha)
                half4 splat = tex2D(_MainTex, splatUV);
                half  alpha = splat.a;

                if (_MaskOnly > 0.5)
                    return half4(alpha, alpha, alpha, 1.0h);

                // Background: texture or solid colour
                half3 bg;
                if (_BgColor.a > 0.5)
                {
                    // Center-square UVs for the background (splat is 1:1 aspect, output is 1:1,
                    // so this is only a factor when the bg texture aspect differs)
                    // Paired empirical frames already share the render resolution and
                    // crop coordinate system.  Applying another centre-square crop here
                    // shifts the real illumination reference horizontally.
                    float2 bgUV = _AlignedReference > 0.5
                        ? srcUV
                        : CenterSquareUV(srcUV,
                            _BgTex_TexelSize.z / max(_BgTex_TexelSize.w, 0.0001),
                            1.0);
                    bg = tex2D(_BgTex, bgUV).rgb;
                }
                else
                {
                    bg = _BgColor.rgb;
                }

                half3 litSplat = splat.rgb;
                if (_AlignedReference > 0.5 && _ReferenceRelightStrength > 0.001)
                {
                    // A Gaussian splat has covariance but no stable surface normal or
                    // Unity lighting pass. Transfer only low-frequency illumination
                    // from the aligned capture so the 3DGS silhouette/detail remains
                    // synthetic while its shadows and highlights follow the real rig.
                    float2 d = _BgTex_TexelSize.xy * _ReferenceBlurPixels;
                    half3 referenceLow = bg * 0.25h;
                    referenceLow += tex2D(_BgTex, clamp(srcUV + float2( d.x, 0), 0.0, 0.9999)).rgb * 0.125h;
                    referenceLow += tex2D(_BgTex, clamp(srcUV + float2(-d.x, 0), 0.0, 0.9999)).rgb * 0.125h;
                    referenceLow += tex2D(_BgTex, clamp(srcUV + float2(0,  d.y), 0.0, 0.9999)).rgb * 0.125h;
                    referenceLow += tex2D(_BgTex, clamp(srcUV + float2(0, -d.y), 0.0, 0.9999)).rgb * 0.125h;
                    referenceLow += tex2D(_BgTex, clamp(srcUV + float2( d.x,  d.y), 0.0, 0.9999)).rgb * 0.0625h;
                    referenceLow += tex2D(_BgTex, clamp(srcUV + float2(-d.x,  d.y), 0.0, 0.9999)).rgb * 0.0625h;
                    referenceLow += tex2D(_BgTex, clamp(srcUV + float2( d.x, -d.y), 0.0, 0.9999)).rgb * 0.0625h;
                    referenceLow += tex2D(_BgTex, clamp(srcUV + float2(-d.x, -d.y), 0.0, 0.9999)).rgb * 0.0625h;

                    const half3 lumaWeights = half3(0.2126h, 0.7152h, 0.0722h);
                    half splatLuma = max(dot(litSplat, lumaWeights), 0.01h);
                    half referenceLuma = dot(referenceLow, lumaWeights);
                    half gain = clamp(referenceLuma / splatLuma,
                        _ReferenceGainRange.x, _ReferenceGainRange.y);
                    litSplat *= lerp(1.0h, gain, (half)_ReferenceRelightStrength);

                    // A small chroma transfer reproduces coloured specular response;
                    // it is deliberately separate from luminance relighting so this
                    // mode cannot silently become a full real-frame replacement.
                    half3 referenceChroma = referenceLow - dot(referenceLow, lumaWeights);
                    half3 splatChroma = litSplat - dot(litSplat, lumaWeights);
                    litSplat += (referenceChroma - splatChroma) *
                        (half)_ReferenceChromaStrength;
                    litSplat = saturate(litSplat);
                }

                half3 col = litSplat * alpha + bg * (1.0 - alpha);
                return half4(col, 1.0);
            }
            ENDHLSL
        }
    }
}
