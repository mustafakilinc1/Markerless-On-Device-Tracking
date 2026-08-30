Shader "Hidden/KeypointPreprocess"
{
    // GPU crop + resize + normalize in one Blit pass.
    //
    // The source is expected to carry a mip chain (see CameraFrameProvider.BlitToFrameRT);
    // without one, tex2Dlod falls back to the base level and the crop aliases.
    // Samples the source frame at a sub-region defined by _CropOffset (normalized UV origin)
    // and _CropScale (normalized UV size), maps it to the full [0,1] range of the target RT,
    // and writes (color - _Mean) * _InvStd into an ARGBHalf target so normalized values
    // can be negative.
    Properties
    {
        _MainTex ("Source", 2D) = "white" {}
        // 0 disables explicit mip selection; see the LOD note in frag().
        _TargetSize ("Model input edge (px)", Float) = 0
    }

    SubShader
    {
        Tags { "RenderType"="Opaque" }
        LOD 100

        Pass
        {
            Name "Preprocess"
            ZTest Always
            ZWrite Off
            Cull Off

            HLSLPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            #include "UnityCG.cginc"

            sampler2D _MainTex;
            float4    _MainTex_ST;
            float4    _MainTex_TexelSize; // (1/w, 1/h, w, h) — filled in by Unity
            float     _TargetSize;   // edge length of the square model input (px);
                                     // 0 or unset falls back to derivative-based LOD
            float3    _Mean;
            float3    _InvStd;
            float2    _CropOffset;  // (u0, v0) in normalized source UV [0,1]
            float2    _CropScale;   // (uw, vw) in normalized source UV
            float     _FlipV;       // 1 = flip V to top-left origin; 0 = bottom-left (passthrough default)
            float     _LinearToSrgb; // 1 = convert linear sample to sRGB before normalization.
                                     // ON for device passthrough (sampled linear in a Linear
                                     // color-space project, but training PNGs are sRGB).
                                     // OFF in ForearmDetectorSelfTest (its source is a PNG
                                     // that is already sRGB-encoded).

            // Exact piecewise linear -> sRGB (matches Unity's LinearToGammaSpaceExact)
            half3 LinearToSRGB(half3 c)
            {
                half3 lo = c * 12.92h;
                half3 hi = 1.055h * pow(max(c, 1e-6h), 1.0h / 2.4h) - 0.055h;
                return half3(
                    c.r <= 0.0031308h ? lo.r : hi.r,
                    c.g <= 0.0031308h ? lo.g : hi.g,
                    c.b <= 0.0031308h ? lo.b : hi.b);
            }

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

            half4 frag(v2f i) : SV_Target
            {
                // i.uv is in [0,1] on the target — map to source crop region
                float2 srcUV = _CropOffset + i.uv * _CropScale;

                // When _FlipV=1, the crop offset was computed in top-left origin
                // but the source texture is bottom-left. Flip Y to compensate.
                if (_FlipV > 0.5)
                    srcUV.y = 1.0 - srcUV.y;

                srcUV = clamp(srcUV, 0.0, 0.9999);

                // Area-filter the downsample. The crop is typically 650-960 source
                // pixels resampled to _TargetSize (192), so one bilinear tap reads a
                // 2x2 corner of a 3.4-5x footprint and aliases badly — while every
                // training crop was resized with a properly supported kernel (PIL
                // BILINEAR in scripts/fine_tune.py). Selecting the matching mip makes
                // the deployed input agree with what the model was trained on.
                // The LOD is computed rather than left to screen-space derivatives:
                // the V flip and the clamp above both perturb them at the edges.
                // A caller that leaves _TargetSize unset (0) keeps the old behaviour
                // rather than silently sampling the smallest mip.
                half3 col;
                if (_TargetSize >= 1.0)
                {
                    float2 cropPx = _CropScale * _MainTex_TexelSize.zw;
                    float  ratio  = max(cropPx.x, cropPx.y) / _TargetSize;
                    float  lod    = max(log2(ratio), 0.0);
                    col = tex2Dlod(_MainTex, float4(srcUV, 0.0, lod)).rgb;
                }
                else
                {
                    col = tex2D(_MainTex, srcUV).rgb;
                }

                // Device passthrough is sampled in LINEAR space (Linear color-space
                // project) but the model was trained on sRGB-encoded PNG pixels.
                // Without this conversion the model input is ~12x too dark
                // (measured: device crops mean 0.042 vs training mean 0.499).
                if (_LinearToSrgb > 0.5)
                    col = LinearToSRGB(col);

                // Standardize: (x - mean) / std
                half3 norm = (col - _Mean) * _InvStd;

                return half4(norm, 1.0);
            }
            ENDHLSL
        }
    }
}
