#pragma once
// Warp H128 Hadamard helpers adapted from exllamav3 quant/hadamard_inner.cuh
// (MIT, see THIRD_PARTY_NOTICES.md).
//
// The 32-lane cross-lane stages pack float pairs into one uint64_t shuffle and
// apply the butterfly sign with a branchless XOR of bit 31. The local 4-element
// butterflies are kept in the engine's exact CPTC16 order so existing logits are
// unchanged.

#include <cuda_fp16.h>
#include <cstdint>

namespace trex {
namespace had {

struct HadHalf4 {
    half2 x;
    half2 y;
};

__device__ __forceinline__ unsigned long long shfl_xor_u64(unsigned long long v, int mask) {
    return __shfl_xor_sync(0xFFFFFFFFu, v, mask);
}

// 32-lane Hadamard on four float values (one 4-element group per lane):
// step i pairs lanes l and l ^ i; sign is XORed into the sign bit (branchless).
__device__ __forceinline__ void shuffle_had_f4x32(float& h0, float& h1, float& h2, float& h3, const int lane_id) {
    #pragma unroll
    for (int i = 1; i < 32; i <<= 1) {
        uint32_t i0 = __float_as_uint(h0);
        uint32_t i1 = __float_as_uint(h1);
        uint32_t i2 = __float_as_uint(h2);
        uint32_t i3 = __float_as_uint(h3);
        uint64_t h01 = static_cast<uint64_t>(i0) | (static_cast<uint64_t>(i1) << 32);
        uint64_t h23 = static_cast<uint64_t>(i2) | (static_cast<uint64_t>(i3) << 32);
        uint64_t ph01 = shfl_xor_u64(static_cast<unsigned long long>(h01), i);
        uint64_t ph23 = shfl_xor_u64(static_cast<unsigned long long>(h23), i);
        float ph0 = __uint_as_float(static_cast<uint32_t>(ph01 & 0xffffffffull));
        float ph1 = __uint_as_float(static_cast<uint32_t>(ph01 >> 32));
        float ph2 = __uint_as_float(static_cast<uint32_t>(ph23 & 0xffffffffull));
        float ph3 = __uint_as_float(static_cast<uint32_t>(ph23 >> 32));
        int32_t sfm = -static_cast<int32_t>(lane_id & i) >> 31;
        i0 ^= static_cast<uint32_t>(sfm) & 0x80000000u;
        i1 ^= static_cast<uint32_t>(sfm) & 0x80000000u;
        i2 ^= static_cast<uint32_t>(sfm) & 0x80000000u;
        i3 ^= static_cast<uint32_t>(sfm) & 0x80000000u;
        h0 = __uint_as_float(i0) + ph0;
        h1 = __uint_as_float(i1) + ph1;
        h2 = __uint_as_float(i2) + ph2;
        h3 = __uint_as_float(i3) + ph3;
    }
}

__device__ __forceinline__ void shuffle_had_f2x32(float& v, float& w, const int lane_id) {
    #pragma unroll
    for (int i = 1; i < 32; i <<= 1) {
        uint64_t vw = static_cast<uint64_t>(__float_as_uint(v)) |
                      (static_cast<uint64_t>(__float_as_uint(w)) << 32);
        uint64_t pvw = shfl_xor_u64(static_cast<unsigned long long>(vw), i);
        float pv = __uint_as_float(static_cast<uint32_t>(pvw & 0xffffffffull));
        float pw = __uint_as_float(static_cast<uint32_t>(pvw >> 32));
        uint32_t vi = __float_as_uint(v);
        uint32_t wi = __float_as_uint(w);
        int32_t sfm = -static_cast<int32_t>(lane_id & i) >> 31;
        vi ^= static_cast<uint32_t>(sfm) & 0x80000000u;
        wi ^= static_cast<uint32_t>(sfm) & 0x80000000u;
        v = __uint_as_float(vi) + pv;
        w = __uint_as_float(wi) + pw;
    }
}

__device__ __forceinline__ float shuffle_had_fx32(float v, const int lane_id) {
    #pragma unroll
    for (int i = 1; i < 32; i <<= 1) {
        float pv = __shfl_xor_sync(0xFFFFFFFFu, v, i);
        uint32_t vi = __float_as_uint(v);
        int32_t sfm = -static_cast<int32_t>(lane_id & i) >> 31;
        vi ^= static_cast<uint32_t>(sfm) & 0x80000000u;
        v = __uint_as_float(vi) + pv;
    }
    return v;
}

__device__ __forceinline__ half2 shuffle_had_h2x32(half2 v, const int lane_id) {
    #pragma unroll
    for (int i = 1; i < 32; i <<= 1) {
        half2 pv = __shfl_xor_sync(0xFFFFFFFFu, v, i);
        uint32_t vi = *reinterpret_cast<uint32_t*>(&v);
        int32_t sfm = -static_cast<int32_t>(lane_id & i) >> 31;
        vi ^= static_cast<uint32_t>(sfm) & 0x80008000u;
        v = __hadd2(*reinterpret_cast<half2*>(&vi), pv);
    }
    return v;
}

// Engine-order warp H128 with final 1/sqrt(128) scale. This matches the
// original CPTC16 cptc_fwht128_warp bit-for-bit: local 4-point butterfly then
// the 32-lane packed shuffle stages.
__device__ __forceinline__ void warp_fwht128_scaled(float (&v)[4], int lane, float inv_sqrt128) {
    float a, b;
    a = v[0]; b = v[2]; v[0] = a + b; v[2] = a - b;
    a = v[1]; b = v[3]; v[1] = a + b; v[3] = a - b;
    a = v[0]; b = v[1]; v[0] = a + b; v[1] = a - b;
    a = v[2]; b = v[3]; v[2] = a + b; v[3] = a - b;
    shuffle_had_f4x32(v[0], v[1], v[2], v[3], lane);
    #pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= inv_sqrt128;
}

// Half vector, half scales (adaptation of exllamav3 had_hf_r_128_inner).
// One warp covers one 128-element chunk; optional input/output scaling.
template <bool pre_scale, bool post_scale>
__device__ inline void had_hf_r_128_inner(
    const half* __restrict__ input_ptr,
    half* __restrict__ output_ptr,
    const half* __restrict__ scale,
    const float r_scale
) {
    int t = threadIdx.x & 31;

    HadHalf4 v = reinterpret_cast<const HadHalf4*>(input_ptr)[t];

    if constexpr (pre_scale) {
        int i = blockIdx.y * 32 + t;
        HadHalf4 scales = reinterpret_cast<const HadHalf4*>(scale)[i];
        v.x = __hmul2(v.x, scales.x);
        v.y = __hmul2(v.y, scales.y);
    }

    float v0 = __half2float(__low2half(v.x));
    float v1 = __half2float(__high2half(v.x));
    float v2 = __half2float(__low2half(v.y));
    float v3 = __half2float(__high2half(v.y));
    float s0 = v0 + v1;
    float d0 = v0 - v1;
    float s1 = v2 + v3;
    float d1 = v2 - v3;
    float h0 = s0 + s1;
    float h1 = d0 + d1;
    float h2 = s0 - s1;
    float h3 = d0 - d1;

    shuffle_had_f4x32(h0, h1, h2, h3, t);
    v.x = __floats2half2_rn(h0 * r_scale, h1 * r_scale);
    v.y = __floats2half2_rn(h2 * r_scale, h3 * r_scale);

    if constexpr (post_scale) {
        int i = blockIdx.y * 32 + t;
        HadHalf4 scales = reinterpret_cast<const HadHalf4*>(scale)[i];
        v.x = __hmul2(v.x, scales.x);
        v.y = __hmul2(v.y, scales.y);
    }

    reinterpret_cast<HadHalf4*>(output_ptr)[t] = v;
}

} // namespace had
} // namespace trex
