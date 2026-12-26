#pragma once
// Portable PTX helpers adapted from exllamav3 (MIT, see THIRD_PARTY_NOTICES.md).
// - FP16 m16n8k16 MMA with the sm_75 two-m16n8k8 Turing fallback
// - BF16 / INT8 MMA wrappers used by the NCQ-v2 prefill kernels (sm_80+)
// - cp.async 4/8/16-byte SMEM copies with commit/wait groups
// - system-scope acquire/release load/store for the CPU<->GPU handoff flags

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace trex {
namespace ptx {

template <typename T, int n>
struct Vec {
    T elems[n];
    __device__ __forceinline__ T& operator[](int i) { return elems[i]; }
    __device__ __forceinline__ const T& operator[](int i) const { return elems[i]; }
};

using FragA = Vec<half2, 4>;
using FragB = Vec<half2, 2>;
using FragC = Vec<float, 4>;

// FP16 @ FP16 + FP32 -> FP32, matching mma.m16n8k16 row.col fragment layout.
// Turing (sm_75) has no m16n8k16; the k=16 op is split into two k=8 ops over
// disjoint halves of K (identical register-to-element mapping).
__device__ __forceinline__ void ptx_mma_m16n8k16(
    const FragA& frag_a, const FragB& frag_b, FragC& frag_c
) {
    const uint32_t* a = reinterpret_cast<const uint32_t*>(&frag_a);
    const uint32_t* b = reinterpret_cast<const uint32_t*>(&frag_b);
    float* c = reinterpret_cast<float*>(&frag_c);
    const float* d = reinterpret_cast<const float*>(&frag_c);

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 750)
    asm(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};\n"
        : "=f"(c[0]), "=f"(c[1]), "=f"(c[2]), "=f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(b[0]),
          "f"(d[0]), "f"(d[1]), "f"(d[2]), "f"(d[3]));
    asm(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};\n"
        : "=f"(c[0]), "=f"(c[1]), "=f"(c[2]), "=f"(c[3])
        : "r"(a[2]), "r"(a[3]), "r"(b[1]),
          "f"(d[0]), "f"(d[1]), "f"(d[2]), "f"(d[3]));
#else
    asm(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=f"(c[0]), "=f"(c[1]), "=f"(c[2]), "=f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(d[0]), "f"(d[1]), "f"(d[2]), "f"(d[3]));
#endif
}

// BF16 @ BF16 + FP32 -> FP32 (sm_80+). Fragment registers are raw uint32 pairs.
// Templated only so the sm<80 error is raised on instantiation, letting this
// header (and the sm_75 fp16 fallback above) compile for Turing targets.
template <typename Dummy = int>
__device__ __forceinline__ void mma_bf16_m16n8k16(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)
    static_assert(sizeof(Dummy) == 0,
                  "mma.m16n8k16.bf16 requires sm_80 or newer (ptx.cuh sm_75 path is fp16 only)");
#else
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

// INT8 (s8 x s8) @ 32 K -> s32 (sm_80+). Fragment registers are raw uint32 quads.
template <typename Dummy = int>
__device__ __forceinline__ void mma_s8_m16n8k32(
    int32_t& c0, int32_t& c1, int32_t& c2, int32_t& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)
    static_assert(sizeof(Dummy) == 0, "mma.m16n8k32.s8 requires sm_80 or newer");
#else
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

// ----------------------------------------------------------------------------
// cp.async (sm_80+), synchronous fallback on older targets
// ----------------------------------------------------------------------------

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)

__device__ __forceinline__ uint32_t cvta_smem(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp_async4(void* smem, const void* gmem, bool pred = true) {
    if (pred) {
        asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n"
                     :: "r"(cvta_smem(smem)), "l"(gmem));
    }
}

__device__ __forceinline__ void cp_async8(void* smem, const void* gmem, bool pred = true) {
    if (pred) {
        asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n"
                     :: "r"(cvta_smem(smem)), "l"(gmem));
    }
}

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, bool pred = true) {
    if (pred) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                     :: "r"(cvta_smem(smem)), "l"(gmem));
    }
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void cp_async_wait_all() {
    asm volatile("cp.async.wait_all;\n" ::: "memory");
}

#else

// Pre-Ampere targets: keep pipeline code valid by executing the copies synchronously.
// Every commit is a no-op and every wait is already satisfied.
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

// ----------------------------------------------------------------------------
// System-scope acquire/release (handoff fallback kernels; sm_70+)
// ----------------------------------------------------------------------------

__device__ __forceinline__ void stg_release_sys_u32(void* p, uint32_t v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("st.release.sys.global.u32 [%0], %1;\n" :: "l"(p), "r"(v) : "memory");
#else
    *reinterpret_cast<volatile uint32_t*>(p) = v;
    __threadfence_system();
#endif
}

__device__ __forceinline__ uint32_t ldg_acquire_sys_u32(const void* p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint32_t v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
    return v;
#else
    __threadfence_system();
    return *reinterpret_cast<const volatile uint32_t*>(p);
#endif
}

__device__ __forceinline__ void stg_release_sys_u64(void* p, uint64_t v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("st.release.sys.global.u64 [%0], %1;\n" :: "l"(p), "l"(v) : "memory");
#else
    *reinterpret_cast<volatile uint64_t*>(p) = v;
    __threadfence_system();
#endif
}

__device__ __forceinline__ uint64_t ldg_acquire_sys_u64(const void* p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint64_t v;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];\n" : "=l"(v) : "l"(p) : "memory");
    return v;
#else
    __threadfence_system();
    return *reinterpret_cast<const volatile uint64_t*>(p);
#endif
}

} // namespace ptx
} // namespace trex
