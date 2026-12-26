#pragma once
// What the T-REX kernels need from the GPU beyond portable CUDA / HIP, for NVIDIA and for AMD:
//
//   NVIDIA         ptx.cuh (inline PTX): cp.async, tensor core mma.s8
//   AMD (ROCm)     plain LDS copies, v_dot4, and for the tile products in tile_acc.cuh WMMA on RDNA3 / RDNA4
//                  and v_dot4 on RDNA2
//
// TREX_EMULATE_AMD = 10 | 11 | 12 builds the RDNA2 / RDNA3 / RDNA4 code paths with CUDA, the AMD instructions written
// out in CUDA, so that their indexing and arithmetic can be checked on an NVIDIA GPU (tools/trex/verify_amd.py). It
// says nothing about how hipcc compiles the real thing.

#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>

#if defined(TREX_EMULATE_AMD) || defined(USE_ROCM)
    #define TREX_AMD 1
#else
    #define TREX_AMD 0
    #include "ptx.cuh"
#endif

// TREX_WMMA: the part has 16x16x16 int8 matrix instructions. TREX_WMMA_GFX12: in the RDNA4 operand layout
#if TREX_AMD
    #if defined(TREX_EMULATE_AMD)
        #define TREX_WMMA (TREX_EMULATE_AMD >= 11)
        #define TREX_WMMA_GFX12 (TREX_EMULATE_AMD == 12)
    #else
        // Upstream's wrappers; EXL3_WMMA_EMULATED marks the parts without v_wmma (RDNA1 / RDNA2)
        #include "../rocm/rdna_wmma.cuh"
        #if defined(EXL3_WMMA_EMULATED)
            #define TREX_WMMA 0
        #else
            #define TREX_WMMA 1
        #endif
        #define TREX_WMMA_GFX12 RDNA_WMMA_GFX12
    #endif
#endif

namespace trex {
namespace ptx {

// Signed int8x4 . signed int8x4 + int32
__device__ __forceinline__ int sdot4(int a, int b, int c) {
#if !TREX_AMD
    return __dp4a(a, b, c);
#else
    #if defined(__HIP_DEVICE_COMPILE__) && !defined(EXL3_FORCE_SCALAR_DOT)
        // v_dot4_i32_iu8 (gfx11+), v_dot4_i32_i8 (RDNA2). RDNA1 without the dot extensions has neither
        if (__builtin_amdgcn_is_invocable(__builtin_amdgcn_sudot4))
            return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
        if (__builtin_amdgcn_is_invocable(__builtin_amdgcn_sdot4))
            return __builtin_amdgcn_sdot4(a, b, c, false);
    #endif
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        c += static_cast<int>(static_cast<int8_t>(a >> (8 * i))) * static_cast<int>(static_cast<int8_t>(b >> (8 * i)));
    return c;
#endif
}

// Low 32 bits of (hi:lo) >> (shift & 31)
__device__ __forceinline__ uint32_t funnel_r(uint32_t lo, uint32_t hi, uint32_t shift) {
#if !TREX_AMD
    return __funnelshift_r(lo, hi, shift);
#else
    return static_cast<uint32_t>(((static_cast<uint64_t>(hi) << 32) | lo) >> (shift & 31u));
#endif
}

#if TREX_AMD

// RDNA has no asynchronous global-to-LDS copy: the tile rings are filled synchronously
__device__ __forceinline__ void cp_async4(void* smem, const void* gmem, bool pred = true) {
    if (pred) *reinterpret_cast<uint32_t*>(smem) = *reinterpret_cast<const uint32_t*>(gmem);
}
__device__ __forceinline__ void cp_async8(void* smem, const void* gmem, bool pred = true) {
    if (pred) *reinterpret_cast<uint64_t*>(smem) = *reinterpret_cast<const uint64_t*>(gmem);
}
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, bool pred = true) {
    if (pred) *reinterpret_cast<uint4*>(smem) = *reinterpret_cast<const uint4*>(gmem);
}
__device__ __forceinline__ void cp_async_commit() {}
template <int N> __device__ __forceinline__ void cp_async_wait() {}
__device__ __forceinline__ void cp_async_wait_all() {}

#endif

} // namespace ptx
} // namespace trex
