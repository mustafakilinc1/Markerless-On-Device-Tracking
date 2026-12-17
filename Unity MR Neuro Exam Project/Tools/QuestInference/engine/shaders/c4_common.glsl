// Shared definitions for the channel-blocked (NC4HW4) kernels.
// Layout: tensor [C,H,W] is stored as [ceil(C/4)][H][W] elements of 4 channels (SVEC). Missing channels are 0.
// Storage (compile-time):  default fp32 vec4 (16 B)  |  STORE_F16: 4 halves packed in a uvec2 (8 B). The packed-uint
//   form needs NO storageBuffer16BitAccess feature (portable fallback; the Quest 3 16-bit storage feature is unverified).
// Math (compile-time):     default fp32 (vec4/mat4)  |  MATH_F16: f16vec4/f16mat4 (needs shaderFloat16).
// UNROLL_HINTS (round 2, "_u" shader variants, engine --unroll 1): [[unroll]] on every loop except the input-channel loop,
// so drivers that do not fully unroll the spec-constant-bounded tile loops (suspected on Mali/AMD: dynamic indexing of the
// accumulator arrays -> register spills to scratch) keep the tile in registers.
#ifdef UNROLL_HINTS
#extension GL_EXT_control_flow_attributes : require
#define UNROLL [[unroll]]
#else
#define UNROLL
#endif
#ifdef MATH_F16
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#define FVEC f16vec4
#define FMAT f16mat4
#define FLT float16_t
#else
#define FVEC vec4
#define FMAT mat4
#define FLT float
#endif

#ifdef STORE_F16
#define SVEC uvec2
#ifdef MATH_F16
FVEC ld(SVEC v) { return f16vec4(unpackFloat2x16(v.x), unpackFloat2x16(v.y)); }  // bit-cast, no conversion
SVEC st(FVEC v) { return uvec2(packFloat2x16(v.xy), packFloat2x16(v.zw)); }
#else
FVEC ld(SVEC v) { return vec4(unpackHalf2x16(v.x), unpackHalf2x16(v.y)); }
// Round 2: packHalf2x16's rounding mode is implementation-defined (the AMD iGPU on this PC gave ~2x the fp16 error of the
// RTX 3060, consistent with round-toward-zero). Pre-round to fp16 precision with round-to-nearest-even in fp32 integer math,
// so the pack is exact on every driver (normal range; fp16 subnormals < 6.1e-5 keep the driver's rounding). 3 int ops/value.
vec2 rne16(vec2 v) {
  uvec2 u = floatBitsToUint(v);
  u += uvec2(0xFFFu) + ((u >> 13) & uvec2(1u));
  return uintBitsToFloat(u & uvec2(0xFFFFE000u));
}
SVEC st(FVEC v) { return uvec2(packHalf2x16(rne16(v.xy)), packHalf2x16(rne16(v.zw))); }
#endif
#else
#define SVEC vec4
FVEC ld(SVEC v) { return FVEC(v); }
SVEC st(FVEC v) { return SVEC(v); }
#endif
const FVEC FZERO = FVEC(0.0);
