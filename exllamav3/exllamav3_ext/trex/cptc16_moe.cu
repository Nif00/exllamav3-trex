// CPTC16 MoE experts, RID 0..8, L = 12 or 14: y2 = W2 @ relu2(W1 @ x) per (token, expert) job.
// Ported from the T-REX engine's cptc16_moe_ops.cu with fp16 latent input.

#include "types.cuh"
#define TREX_CPTC_DEFINE_CONSTANTS
#include "codebook.cuh"
#undef TREX_CPTC_DEFINE_CONSTANTS
#include "tile_acc.cuh"
#include "hadamard.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

namespace trex {

static constexpr float CPTC_G_SCALE_128 = 0.02094541313872015f;
static constexpr float CPTC_INV_SQRT128 = 0.08838834764831845f;
static constexpr int   CPTC_LAT_DIM     = 768;
static constexpr int   CPTC_HID_DIM     = 4096;
static constexpr int   CPTC_W1_KT       = CPTC_LAT_DIM / 16; // 48
static constexpr int   CPTC_W2_RT       = CPTC_LAT_DIM / 16; // 48
static constexpr int   CPTC_W2_KT       = CPTC_HID_DIM / 16; // 256
static constexpr int   CPTC_MAX_NW      = 28;

// cp.async ring for the 16x16 CPTC trellis tiles: one ring entry holds two
// consecutive kt tiles (one mma.m16n8k32 K=32 step). SP stages hide VRAM
// latency across the long W2 K=4096 loop and the grouped prefill kernel.
static constexpr int   CPTC_PAIR_STAGES = 3;

__device__ __forceinline__ uint32_t cptc_xor128(uint32_t s, int K) {
    return cptc::xor128(s, K);
}

__device__ __forceinline__ float cptc_clamped_relu2_bf16(float x) {
    __nv_bfloat16 cb = __float2bfloat16(16.0f * tanhf(x * 0.0625f));
    float c = __bfloat162float(cb);
    return (c > 0.0f) ? (c * c) : 0.0f;
}

__device__ __forceinline__ void cptc_fwht128_warp(float (&v)[4], int lane) {
    had::warp_fwht128_scaled(v, lane, CPTC_INV_SQRT128);
}

// Issue the cp.async copies for one (kt, kt+1) trellis pair into ring slot.
template <int NWARPS, int SP>
__device__ __forceinline__ void cptc_ring_issue_pair(
    uint32_t (*ring)[NWARPS][2][CPTC_MAX_NW],
    int slot, int warp, int lane,
    const uint32_t* row_ptr, int nw, int pair_idx, int n_pairs
) {
    if (pair_idx < n_pairs && lane < nw) {
        ptx::cp_async4(&ring[slot][warp][0][lane], &row_ptr[(size_t)(pair_idx * 2) * nw + lane]);
        ptx::cp_async4(&ring[slot][warp][1][lane], &row_ptr[(size_t)(pair_idx * 2 + 1) * nw + lane]);
    }
}

__device__ __forceinline__ void cptc_quant64_i8(
    float v0, float v1, int lane, int base64, int8_t* out_i8, float* out_sc
) {
    float mx = fmaxf(fabsf(v0), fabsf(v1));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
    }
    float sc = (mx > 1e-12f) ? (mx / 127.0f) : 1.0f;
    float inv = 1.0f / sc;
    int q0 = max(-127, min(127, __float2int_rn(v0 * inv)));
    int q1 = max(-127, min(127, __float2int_rn(v1 * inv)));
    out_i8[base64 + lane]      = (int8_t)q0;
    out_i8[base64 + lane + 32] = (int8_t)q1;
    if (lane == 0) out_sc[base64 >> 6] = sc;
}

// ============================================================================
// 1. Prepare per-active-expert rotated INT8 latent input x_rot = H128(x * su1)
// Grid: n_jobs, Block: 192 (6 warps x 128 = 768)
// ============================================================================
__global__ void cptc16_prep_x_rht_q64_kernel(
    const __half* __restrict__ lat_in, // [T, 768]
    const ExpertDescV2W1* __restrict__ descs, // [n_jobs]
    int8_t* __restrict__ x_i8,                // [n_jobs, 768]
    float* __restrict__ x_sc                  // [n_jobs, 12]
) {
    const int j = blockIdx.x;
    const ExpertDescV2W1 d = descs[j];
    const __half* x = lat_in + (size_t)d.tok_idx * CPTC_LAT_DIM;
    int8_t* oi = x_i8 + (size_t)j * CPTC_LAT_DIM;
    float*  os = x_sc + (size_t)j * (CPTC_LAT_DIM / 64);

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int base = warp * 128;
    float v[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int idx = base + lane + k * 32;
        v[k] = __half2float(x[idx]) * __half2float(d.su[idx]);
    }
    cptc_fwht128_warp(v, lane);
    cptc_quant64_i8(v[0], v[1], lane, base,      oi, os);
    cptc_quant64_i8(v[2], v[3], lane, base + 64, oi, os);
}

// ============================================================================
// Shared helper: decode one quad for ANY rate_id (0..8) & l_bits (12 or 14)
// ============================================================================
__device__ __forceinline__ int32_t cptc_decode_quad_dyn(
    const uint32_t* __restrict__ st,
    int bp, int nw, int K0, int K1, int K2, int K3, uint32_t lmask,
    const uint32_t (*__restrict__ s_lut_sh)[128]
) {
    int wi = bp >> 5;
    int bo = bp & 31;
    uint32_t w0 = st[wi];
    uint32_t w1 = st[(wi + 1 == nw) ? 0 : (wi + 1)];
    uint32_t win = ptx::funnel_r(w0, w1, bo);
    uint32_t s3 =  win                    & lmask;
    uint32_t s2 = (win >>  K3)            & lmask;
    uint32_t s1 = (win >> (K3 + K2))      & lmask;
    uint32_t s0 = (win >> (K3 + K2 + K1)) & lmask;
    return (int32_t)(
        s_lut_sh[0][cptc_xor128(s0, K0)] |
        s_lut_sh[1][cptc_xor128(s1, K1)] |
        s_lut_sh[2][cptc_xor128(s2, K2)] |
        s_lut_sh[3][cptc_xor128(s3, K3)]
    );
}

// ============================================================================
// Fused/grouped CPTC16 kernels (multi-token weight reuse inside one expert run)
// ============================================================================
template <int GMAX>
__device__ __forceinline__ void cptc16_w1_body(
    const ExpertDescV2W1* __restrict__ descs1,
    const ExpertDescV2W2* __restrict__ descs2,
    const RunV2& run, int chunk,
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_sc,
    int8_t* __restrict__ h_i8,
    float* __restrict__ h_sc,
    const uint32_t (*s_lut_sh)[128],
    uint32_t (*s_tile)[8][2][CPTC_MAX_NW],
    float (*s_y)[128]
) {
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int lane_row  = lane & 15;
    const int lane_half = lane >> 4;
    const int q0  = lane_row * 4 + lane_half * 2;
    const int rt  = chunk * 8 + warp;
    const int j0  = run.job_start;
    const int G   = run.job_count;

    const ExpertDescV2W1 d1 = descs1[j0];
    const ExpertDescV2W2 d2 = descs2[j0];
    const int rid = d1.rate_id;
    const int K0 = c_CPTC_KTAB[rid][0];
    const int K1 = c_CPTC_KTAB[rid][1];
    const int K2 = c_CPTC_KTAB[rid][2];
    const int K3 = c_CPTC_KTAB[rid][3];
    const int B4 = K0 + K1 + K2 + K3;
    const int nw = 2 * B4;
    const uint32_t lmask = (1u << d1.l_bits) - 1u;
    const int bp0 = (63 - q0) * B4;
    const int bp1 = bp0 - B4;

    const uint32_t* row_ptr = reinterpret_cast<const uint32_t*>(d1.tiles) + (size_t)rt * CPTC_W1_KT * nw;
    constexpr int n_pairs = CPTC_W1_KT / 2;
    #pragma unroll
    for (int s = 0; s < CPTC_PAIR_STAGES - 1; ++s) {
        cptc_ring_issue_pair<8, CPTC_PAIR_STAGES>(s_tile, s, warp, lane, row_ptr, nw, s, n_pairs);
        ptx::cp_async_commit();
    }

    float acc[GMAX];
    int32_t iacc[GMAX];
    #pragma unroll
    for (int g = 0; g < GMAX; ++g) { acc[g] = 0.0f; iacc[g] = 0; }
    for (int pair = 0; pair < n_pairs; ++pair) {
        ptx::cp_async_wait<CPTC_PAIR_STAGES - 2>();
        __syncwarp();
        const int np = pair + CPTC_PAIR_STAGES - 1;
        cptc_ring_issue_pair<8, CPTC_PAIR_STAGES>(s_tile, np % CPTC_PAIR_STAGES, warp, lane, row_ptr, nw, np, n_pairs);
        ptx::cp_async_commit();
        const int slot = pair % CPTC_PAIR_STAGES;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int kt = pair * 2 + h;
            const uint32_t* st = s_tile[slot][warp][h];
            int32_t wp0 = cptc_decode_quad_dyn(st, bp0, nw, K0, K1, K2, K3, lmask, s_lut_sh);
            int32_t wp1 = cptc_decode_quad_dyn(st, bp1, nw, K0, K1, K2, K3, lmask, s_lut_sh);
            const int xbase = kt * 4 + lane_half * 2;
            #pragma unroll
            for (int g = 0; g < GMAX; ++g) {
                if (GMAX == 1 || g < G) {
                    const int32_t* xi = reinterpret_cast<const int32_t*>(x_i8 + (size_t)(j0 + g) * CPTC_LAT_DIM);
                    iacc[g] = ptx::sdot4(wp0, xi[xbase + 0], iacc[g]);
                    iacc[g] = ptx::sdot4(wp1, xi[xbase + 1], iacc[g]);
                    if ((kt & 3) == 3) {
                        acc[g] += (float)iacc[g] * x_sc[(size_t)(j0 + g) * (CPTC_LAT_DIM / 64) + (kt >> 2)];
                        iacc[g] = 0;
                    }
                }
            }
        }
    }
    #pragma unroll
    for (int g = 0; g < GMAX; ++g) {
        if (GMAX == 1 || g < G) {
            float a = acc[g] + __shfl_xor_sync(0xFFFFFFFFu, acc[g], 16);
            if (lane_half == 0) s_y[g][warp * 16 + lane_row] = a * CPTC_G_SCALE_128;
        }
    }
    __syncthreads();

    if (warp < GMAX && warp < G) {
        const int g = warp;
        const int base = chunk * 128;
        const __half* sv1 = d1.sv;
        const __half* su2 = d2.su;
        float v[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) v[k] = s_y[g][lane + k * 32];
        cptc_fwht128_warp(v, lane);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int idx = base + lane + k * 32;
            v[k] = cptc_clamped_relu2_bf16(v[k] * __half2float(sv1[idx])) * __half2float(su2[idx]);
        }
        cptc_fwht128_warp(v, lane);
        int8_t* oh = h_i8 + (size_t)(j0 + g) * CPTC_HID_DIM;
        float* ohs = h_sc + (size_t)(j0 + g) * (CPTC_HID_DIM / 64);
        cptc_quant64_i8(v[0], v[1], lane, base,      oh, ohs);
        cptc_quant64_i8(v[2], v[3], lane, base + 64, oh, ohs);
    }
}

template <int GMAX>
__device__ __forceinline__ void cptc16_w1_body_tc(
    const ExpertDescV2W1* __restrict__ descs1,
    const ExpertDescV2W2* __restrict__ descs2,
    const RunV2& run, int chunk,
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_sc,
    int8_t* __restrict__ h_i8,
    float* __restrict__ h_sc,
    const uint32_t (*s_lut_sh)[128],
    uint32_t (*s_tile)[8][2][CPTC_MAX_NW],
    float (*s_y)[128],
    uint8_t (*s_a)[16 * 36]
) {
    constexpr int NTILES = (GMAX > 16) ? 4 : ((GMAX > 8) ? 2 : 1);
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int lane_row  = lane & 15;
    const int lane_half = lane >> 4;
    const int rt  = chunk * 8 + warp;
    const int j0  = run.job_start;
    const int G   = run.job_count;

    const ExpertDescV2W1 d1 = descs1[j0];
    const ExpertDescV2W2 d2 = descs2[j0];
    const int rid = d1.rate_id;
    const int K0 = c_CPTC_KTAB[rid][0];
    const int K1 = c_CPTC_KTAB[rid][1];
    const int K2 = c_CPTC_KTAB[rid][2];
    const int K3 = c_CPTC_KTAB[rid][3];
    const int B4 = K0 + K1 + K2 + K3;
    const int nw = 2 * B4;
    const uint32_t lmask = (1u << d1.l_bits) - 1u;
    const int q0  = lane_row * 4 + lane_half * 2;
    const int bp0 = (63 - q0) * B4;
    const int bp1 = bp0 - B4;

    const uint32_t* row_ptr = reinterpret_cast<const uint32_t*>(d1.tiles) + (size_t)rt * CPTC_W1_KT * nw;
    TileAcc<NTILES> acc;
    acc.clear();
    uint8_t* wa = s_a[warp];
    const int off0 = lane_row * 36 + lane_half * 8;
    const int off1 = off0 + 16;

    constexpr int n_pairs = CPTC_W1_KT / 2;
    #pragma unroll
    for (int s = 0; s < CPTC_PAIR_STAGES - 1; ++s) {
        cptc_ring_issue_pair<8, CPTC_PAIR_STAGES>(s_tile, s, warp, lane, row_ptr, nw, s, n_pairs);
        ptx::cp_async_commit();
    }
    for (int pair = 0; pair < n_pairs; ++pair) {
        ptx::cp_async_wait<CPTC_PAIR_STAGES - 2>();
        __syncwarp();
        const int np = pair + CPTC_PAIR_STAGES - 1;
        cptc_ring_issue_pair<8, CPTC_PAIR_STAGES>(s_tile, np % CPTC_PAIR_STAGES, warp, lane, row_ptr, nw, np, n_pairs);
        ptx::cp_async_commit();
        const int slot = pair % CPTC_PAIR_STAGES;
        const int32_t wp0a = cptc_decode_quad_dyn(s_tile[slot][warp][0], bp0, nw, K0, K1, K2, K3, lmask, s_lut_sh);
        const int32_t wp1a = cptc_decode_quad_dyn(s_tile[slot][warp][0], bp1, nw, K0, K1, K2, K3, lmask, s_lut_sh);
        const int32_t wp0b = cptc_decode_quad_dyn(s_tile[slot][warp][1], bp0, nw, K0, K1, K2, K3, lmask, s_lut_sh);
        const int32_t wp1b = cptc_decode_quad_dyn(s_tile[slot][warp][1], bp1, nw, K0, K1, K2, K3, lmask, s_lut_sh);
        *reinterpret_cast<uint32_t*>(wa + off0)     = (uint32_t)wp0a;
        *reinterpret_cast<uint32_t*>(wa + off0 + 4) = (uint32_t)wp1a;
        *reinterpret_cast<uint32_t*>(wa + off1)     = (uint32_t)wp0b;
        *reinterpret_cast<uint32_t*>(wa + off1 + 4) = (uint32_t)wp1b;
        __syncwarp();

        acc.mma(wa, x_i8 + (size_t)j0 * CPTC_LAT_DIM + pair * 32, CPTC_LAT_DIM, G, (pair & 1) == 0);
        if (pair & 1)
            acc.fold(x_sc + (size_t)j0 * (CPTC_LAT_DIM / 64) + (pair >> 1), CPTC_LAT_DIM / 64, G);
    }
    acc.store(s_y, warp, G, CPTC_G_SCALE_128);
    __syncthreads();

    for (int g = warp; g < GMAX && g < G; g += 8) {
        const int base = chunk * 128;
        const __half* sv1 = d1.sv;
        const __half* su2 = d2.su;
        float v[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) v[k] = s_y[g][lane + k * 32];
        cptc_fwht128_warp(v, lane);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int idx = base + lane + k * 32;
            v[k] = cptc_clamped_relu2_bf16(v[k] * __half2float(sv1[idx])) * __half2float(su2[idx]);
        }
        cptc_fwht128_warp(v, lane);
        int8_t* oh = h_i8 + (size_t)(j0 + g) * CPTC_HID_DIM;
        float* ohs = h_sc + (size_t)(j0 + g) * (CPTC_HID_DIM / 64);
        cptc_quant64_i8(v[0], v[1], lane, base,      oh, ohs);
        cptc_quant64_i8(v[2], v[3], lane, base + 64, oh, ohs);
    }
}

__global__ void __launch_bounds__(256) cptc16_fused_w1_grouped_kernel(
    const ExpertDescV2W1* __restrict__ descs1,
    const ExpertDescV2W2* __restrict__ descs2,
    const RunV2* __restrict__ runs,
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_sc,
    int8_t* __restrict__ h_i8,
    float* __restrict__ h_sc
) {
    __shared__ uint32_t s_lut_sh[4][128];
    __shared__ uint32_t s_tile[CPTC_PAIR_STAGES][8][2][CPTC_MAX_NW];
    __shared__ float s_y[32][128];
    __shared__ __align__(16) uint8_t s_a[8][16 * 36];
    const int tid = threadIdx.x;
    for (int i = tid; i < 128; i += blockDim.x) {
        uint32_t b = (uint32_t)(uint8_t)c_CPTC_T128_I8[i];
        s_lut_sh[0][i] = b;
        s_lut_sh[1][i] = b << 8;
        s_lut_sh[2][i] = b << 16;
        s_lut_sh[3][i] = b << 24;
    }
    __syncthreads();
    const int run_idx = blockIdx.x >> 5;
    const int chunk   = blockIdx.x & 31;
    const RunV2 run = runs[run_idx];
    if (run.job_count <= 1)
        cptc16_w1_body<1>(descs1, descs2, run, chunk, x_i8, x_sc, h_i8, h_sc, s_lut_sh, s_tile, s_y);
    else if (run.job_count <= 2)
        cptc16_w1_body_tc<2>(descs1, descs2, run, chunk, x_i8, x_sc, h_i8, h_sc, s_lut_sh, s_tile, s_y, s_a);
    else if (run.job_count <= 4)
        cptc16_w1_body_tc<4>(descs1, descs2, run, chunk, x_i8, x_sc, h_i8, h_sc, s_lut_sh, s_tile, s_y, s_a);
    else if (run.job_count <= 8)
        cptc16_w1_body_tc<8>(descs1, descs2, run, chunk, x_i8, x_sc, h_i8, h_sc, s_lut_sh, s_tile, s_y, s_a);
    else if (run.job_count <= 16)
        cptc16_w1_body_tc<16>(descs1, descs2, run, chunk, x_i8, x_sc, h_i8, h_sc, s_lut_sh, s_tile, s_y, s_a);
    else
        cptc16_w1_body_tc<32>(descs1, descs2, run, chunk, x_i8, x_sc, h_i8, h_sc, s_lut_sh, s_tile, s_y, s_a);
}

template <int GMAX>
__device__ __forceinline__ void cptc16_w2_body(
    const ExpertDescV2W2* __restrict__ descs2,
    const RunV2& run, int chunk,
    const int8_t* __restrict__ h_i8,
    const float* __restrict__ h_sc,
    float* __restrict__ y2_out,
    const uint32_t (*s_lut_sh)[128],
    uint32_t (*s_tile)[8][2][CPTC_MAX_NW],
    float (*s_y)[128]
) {
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int lane_row  = lane & 15;
    const int lane_half = lane >> 4;
    const int q0  = lane_row * 4 + lane_half * 2;
    const int rt  = chunk * 8 + warp;
    const int j0  = run.job_start;
    const int G   = run.job_count;

    const ExpertDescV2W2 d = descs2[j0];
    const int rid = d.rate_id;
    const int K0 = c_CPTC_KTAB[rid][0];
    const int K1 = c_CPTC_KTAB[rid][1];
    const int K2 = c_CPTC_KTAB[rid][2];
    const int K3 = c_CPTC_KTAB[rid][3];
    const int B4 = K0 + K1 + K2 + K3;
    const int nw = 2 * B4;
    const uint32_t lmask = (1u << d.l_bits) - 1u;
    const int bp0 = (63 - q0) * B4;
    const int bp1 = bp0 - B4;

    const uint32_t* row_ptr = reinterpret_cast<const uint32_t*>(d.tiles) + (size_t)rt * CPTC_W2_KT * nw;
    constexpr int n_pairs = CPTC_W2_KT / 2;
    #pragma unroll
    for (int s = 0; s < CPTC_PAIR_STAGES - 1; ++s) {
        cptc_ring_issue_pair<8, CPTC_PAIR_STAGES>(s_tile, s, warp, lane, row_ptr, nw, s, n_pairs);
        ptx::cp_async_commit();
    }

    float acc[GMAX];
    int32_t iacc[GMAX];
    const int32_t* hrow[GMAX];
    #pragma unroll
    for (int g = 0; g < GMAX; ++g) {
        acc[g] = 0.0f; iacc[g] = 0;
        hrow[g] = reinterpret_cast<const int32_t*>(h_i8 + (size_t)(j0 + g) * CPTC_HID_DIM);
    }
    for (int pair = 0; pair < n_pairs; ++pair) {
        ptx::cp_async_wait<CPTC_PAIR_STAGES - 2>();
        __syncwarp();
        const int np = pair + CPTC_PAIR_STAGES - 1;
        cptc_ring_issue_pair<8, CPTC_PAIR_STAGES>(s_tile, np % CPTC_PAIR_STAGES, warp, lane, row_ptr, nw, np, n_pairs);
        ptx::cp_async_commit();
        const int slot = pair % CPTC_PAIR_STAGES;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int kt = pair * 2 + h;
            const uint32_t* st = s_tile[slot][warp][h];
            int32_t wp0 = cptc_decode_quad_dyn(st, bp0, nw, K0, K1, K2, K3, lmask, s_lut_sh);
            int32_t wp1 = cptc_decode_quad_dyn(st, bp1, nw, K0, K1, K2, K3, lmask, s_lut_sh);
            const int hbase = kt * 4 + lane_half * 2;
            #pragma unroll
            for (int g = 0; g < GMAX; ++g) {
                if (GMAX == 1 || g < G) {
                    iacc[g] = ptx::sdot4(wp0, hrow[g][hbase + 0], iacc[g]);
                    iacc[g] = ptx::sdot4(wp1, hrow[g][hbase + 1], iacc[g]);
                    if ((kt & 3) == 3) {
                        acc[g] += (float)iacc[g] * h_sc[(size_t)(j0 + g) * (CPTC_HID_DIM / 64) + (kt >> 2)];
                        iacc[g] = 0;
                    }
                }
            }
        }
    }
    #pragma unroll
    for (int g = 0; g < GMAX; ++g) {
        if (GMAX == 1 || g < G) {
            float a = acc[g] + __shfl_xor_sync(0xFFFFFFFFu, acc[g], 16);
            if (lane_half == 0) s_y[g][warp * 16 + lane_row] = a * CPTC_G_SCALE_128;
        }
    }
    __syncthreads();

    if (warp < GMAX && warp < G) {
        const int g = warp;
        const int base = chunk * 128;
        const __half* sv2 = d.sv;
        float v[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) v[k] = s_y[g][lane + k * 32];
        cptc_fwht128_warp(v, lane);
        float* oy = y2_out + (size_t)(j0 + g) * CPTC_LAT_DIM;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int idx = base + lane + k * 32;
            oy[idx] = v[k] * __half2float(sv2[idx]);
        }
    }
}

template <int GMAX>
__device__ __forceinline__ void cptc16_w2_body_tc(
    const ExpertDescV2W2* __restrict__ descs2,
    const RunV2& run, int chunk,
    const int8_t* __restrict__ h_i8,
    const float* __restrict__ h_sc,
    float* __restrict__ y2_out,
    const uint32_t (*s_lut_sh)[128],
    uint32_t (*s_tile)[8][2][CPTC_MAX_NW],
    float (*s_y)[128],
    uint8_t (*s_a)[16 * 36]
) {
    constexpr int NTILES = (GMAX > 16) ? 4 : ((GMAX > 8) ? 2 : 1);
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int lane_row  = lane & 15;
    const int lane_half = lane >> 4;
    const int rt  = chunk * 8 + warp;
    const int j0  = run.job_start;
    const int G   = run.job_count;

    const ExpertDescV2W2 d = descs2[j0];
    const int rid = d.rate_id;
    const int K0 = c_CPTC_KTAB[rid][0];
    const int K1 = c_CPTC_KTAB[rid][1];
    const int K2 = c_CPTC_KTAB[rid][2];
    const int K3 = c_CPTC_KTAB[rid][3];
    const int B4 = K0 + K1 + K2 + K3;
    const int nw = 2 * B4;
    const uint32_t lmask = (1u << d.l_bits) - 1u;
    const int q0  = lane_row * 4 + lane_half * 2;
    const int bp0 = (63 - q0) * B4;
    const int bp1 = bp0 - B4;

    const uint32_t* row_ptr = reinterpret_cast<const uint32_t*>(d.tiles) + (size_t)rt * CPTC_W2_KT * nw;
    TileAcc<NTILES> acc;
    acc.clear();
    uint8_t* wa = s_a[warp];
    const int off0 = lane_row * 36 + lane_half * 8;
    const int off1 = off0 + 16;

    constexpr int n_pairs = CPTC_W2_KT / 2;
    #pragma unroll
    for (int s = 0; s < CPTC_PAIR_STAGES - 1; ++s) {
        cptc_ring_issue_pair<8, CPTC_PAIR_STAGES>(s_tile, s, warp, lane, row_ptr, nw, s, n_pairs);
        ptx::cp_async_commit();
    }
    for (int pair = 0; pair < n_pairs; ++pair) {
        ptx::cp_async_wait<CPTC_PAIR_STAGES - 2>();
        __syncwarp();
        const int np = pair + CPTC_PAIR_STAGES - 1;
        cptc_ring_issue_pair<8, CPTC_PAIR_STAGES>(s_tile, np % CPTC_PAIR_STAGES, warp, lane, row_ptr, nw, np, n_pairs);
        ptx::cp_async_commit();
        const int slot = pair % CPTC_PAIR_STAGES;
        const int32_t wp0a = cptc_decode_quad_dyn(s_tile[slot][warp][0], bp0, nw, K0, K1, K2, K3, lmask, s_lut_sh);
        const int32_t wp1a = cptc_decode_quad_dyn(s_tile[slot][warp][0], bp1, nw, K0, K1, K2, K3, lmask, s_lut_sh);
        const int32_t wp0b = cptc_decode_quad_dyn(s_tile[slot][warp][1], bp0, nw, K0, K1, K2, K3, lmask, s_lut_sh);
        const int32_t wp1b = cptc_decode_quad_dyn(s_tile[slot][warp][1], bp1, nw, K0, K1, K2, K3, lmask, s_lut_sh);
        *reinterpret_cast<uint32_t*>(wa + off0)     = (uint32_t)wp0a;
        *reinterpret_cast<uint32_t*>(wa + off0 + 4) = (uint32_t)wp1a;
        *reinterpret_cast<uint32_t*>(wa + off1)     = (uint32_t)wp0b;
        *reinterpret_cast<uint32_t*>(wa + off1 + 4) = (uint32_t)wp1b;
        __syncwarp();

        acc.mma(wa, h_i8 + (size_t)j0 * CPTC_HID_DIM + pair * 32, CPTC_HID_DIM, G, (pair & 1) == 0);
        if (pair & 1)
            acc.fold(h_sc + (size_t)j0 * (CPTC_HID_DIM / 64) + (pair >> 1), CPTC_HID_DIM / 64, G);
    }
    acc.store(s_y, warp, G, CPTC_G_SCALE_128);
    __syncthreads();

    for (int g = warp; g < GMAX && g < G; g += 8) {
        const int base = chunk * 128;
        const __half* sv2 = d.sv;
        float v[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) v[k] = s_y[g][lane + k * 32];
        cptc_fwht128_warp(v, lane);
        float* oy = y2_out + (size_t)(j0 + g) * CPTC_LAT_DIM;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int idx = base + lane + k * 32;
            oy[idx] = v[k] * __half2float(sv2[idx]);
        }
    }
}

__global__ void __launch_bounds__(256) cptc16_fused_w2_grouped_kernel(
    const ExpertDescV2W2* __restrict__ descs2,
    const RunV2* __restrict__ runs,
    const int8_t* __restrict__ h_i8,
    const float* __restrict__ h_sc,
    float* __restrict__ y2_out
) {
    __shared__ uint32_t s_lut_sh[4][128];
    __shared__ uint32_t s_tile[CPTC_PAIR_STAGES][8][2][CPTC_MAX_NW];
    __shared__ float s_y[32][128];
    __shared__ __align__(16) uint8_t s_a[8][16 * 36];
    const int tid = threadIdx.x;
    for (int i = tid; i < 128; i += blockDim.x) {
        uint32_t b = (uint32_t)(uint8_t)c_CPTC_T128_I8[i];
        s_lut_sh[0][i] = b;
        s_lut_sh[1][i] = b << 8;
        s_lut_sh[2][i] = b << 16;
        s_lut_sh[3][i] = b << 24;
    }
    __syncthreads();
    const int run_idx = blockIdx.x / 6;
    const int chunk   = blockIdx.x - run_idx * 6;
    const RunV2 run = runs[run_idx];
    if (run.job_count <= 1)
        cptc16_w2_body<1>(descs2, run, chunk, h_i8, h_sc, y2_out, s_lut_sh, s_tile, s_y);
    else if (run.job_count <= 2)
        cptc16_w2_body_tc<2>(descs2, run, chunk, h_i8, h_sc, y2_out, s_lut_sh, s_tile, s_y, s_a);
    else if (run.job_count <= 4)
        cptc16_w2_body_tc<4>(descs2, run, chunk, h_i8, h_sc, y2_out, s_lut_sh, s_tile, s_y, s_a);
    else if (run.job_count <= 8)
        cptc16_w2_body_tc<8>(descs2, run, chunk, h_i8, h_sc, y2_out, s_lut_sh, s_tile, s_y, s_a);
    else if (run.job_count <= 16)
        cptc16_w2_body_tc<16>(descs2, run, chunk, h_i8, h_sc, y2_out, s_lut_sh, s_tile, s_y, s_a);
    else
        cptc16_w2_body_tc<32>(descs2, run, chunk, h_i8, h_sc, y2_out, s_lut_sh, s_tile, s_y, s_a);
}

void launch_cptc16_prep_x_rht_q64(
    const __half* lat_in, const ExpertDescV2W1* descs,
    int8_t* x_i8, float* x_sc, int n_jobs, cudaStream_t s
) {
    if (n_jobs <= 0) return;
    cptc16_prep_x_rht_q64_kernel<<<n_jobs, 192, 0, s>>>(lat_in, descs, x_i8, x_sc);
}

void launch_cptc16_fused_w1_grouped(
    const ExpertDescV2W1* descs1, const ExpertDescV2W2* descs2,
    const RunV2* runs, int n_runs,
    const int8_t* x_i8, const float* x_sc,
    int8_t* h_i8, float* h_sc, cudaStream_t s
) {
    if (n_runs <= 0) return;
    cptc16_fused_w1_grouped_kernel<<<n_runs * 32, 256, 0, s>>>(
        descs1, descs2, runs, x_i8, x_sc, h_i8, h_sc);
}

void launch_cptc16_fused_w2_grouped(
    const ExpertDescV2W2* descs2, const RunV2* runs, int n_runs,
    const int8_t* h_i8, const float* h_sc, float* y2_out, cudaStream_t s
) {
    if (n_runs <= 0) return;
    cptc16_fused_w2_grouped_kernel<<<n_runs * 6, 256, 0, s>>>(
        descs2, runs, h_i8, h_sc, y2_out);
}

} // namespace trex
