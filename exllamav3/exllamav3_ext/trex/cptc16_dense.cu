// CPTC16 matrix-vector (decode) and matrix-matrix (prefill) products, RID 9..13, L = 12.
// Ported from the T-REX engine's cptc16_dense_ops.cu with fp16 activations.

#include "types.cuh"
#include "codebook.cuh"
#include "tile_acc.cuh"
#include "hadamard.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <math.h>
#include <stdint.h>

namespace trex {
namespace {

static constexpr float DENSE_G_SCALE_128 = 0.02094541313872015f;
static constexpr float DENSE_INV_SQRT128 = 0.08838834764831845f;
static constexpr int   DENSE_TILE_CHUNK  = 64;
static constexpr int   DENSE_GEMV_STAGES = 3;

__device__ __constant__ int8_t c_DENSE_T128[128] = {
    -127, -108,  -99,  -92,  -86,  -82,  -78,  -75,  -72,  -69,  -66,  -64,  -62,  -60,  -58,  -56,
     -54,  -52,  -51,  -49,  -47,  -46,  -44,  -43,  -42,  -40,  -39,  -38,  -36,  -35,  -34,  -33,
     -32,  -30,  -29,  -28,  -27,  -26,  -25,  -24,  -23,  -22,  -21,  -20,  -19,  -18,  -17,  -16,
     -15,  -14,  -13,  -12,  -11,  -10,   -9,   -8,   -7,   -6,   -5,   -4,   -3,   -2,   -1,    0,
       0,    1,    2,    3,    4,    5,    6,    7,    8,    9,   10,   11,   12,   13,   14,   15,
      16,   17,   18,   19,   20,   21,   22,   23,   24,   25,   26,   27,   28,   29,   30,   32,
      33,   34,   35,   36,   38,   39,   40,   42,   43,   44,   46,   47,   49,   51,   52,   54,
      56,   58,   60,   62,   64,   66,   69,   72,   75,   78,   82,   86,   92,   99,  108,  127
};

template <int RID> struct DenseRate;
template <> struct DenseRate<9>  { static constexpr int K0=4, K1=4, K2=4, K3=4, B4=16, NW=32; };
template <> struct DenseRate<10> { static constexpr int K0=5, K1=4, K2=4, K3=4, B4=17, NW=34; };
template <> struct DenseRate<11> { static constexpr int K0=5, K1=4, K2=5, K3=4, B4=18, NW=36; };
template <> struct DenseRate<12> { static constexpr int K0=5, K1=5, K2=5, K3=5, B4=20, NW=40; };
template <> struct DenseRate<13> { static constexpr int K0=6, K1=6, K2=6, K3=6, B4=24, NW=48; };

__device__ __forceinline__ void dense_quant64_i8(
    float v0, float v1, int lane, int base64, int8_t* out_i8, float* out_sc
) {
    float mx = fmaxf(fabsf(v0), fabsf(v1));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
    float sc = (mx > 1e-12f) ? (mx / 127.0f) : 1.0f;
    float inv = 1.0f / sc;
    out_i8[base64 + lane]      = (int8_t)max(-127, min(127, __float2int_rn(v0 * inv)));
    out_i8[base64 + lane + 32] = (int8_t)max(-127, min(127, __float2int_rn(v1 * inv)));
    if (lane == 0) out_sc[base64 >> 6] = sc;
}

template <int K0, int K1, int K2, int K3, int NW>
__device__ __forceinline__ int32_t dense_decode_quad_l12(
    const uint32_t* __restrict__ st, int bp, const uint32_t (*__restrict__ s_lut)[128]
) {
    const int wi = bp >> 5;
    const int bo = bp & 31;
    const uint32_t w0 = st[wi];
    const uint32_t w1 = st[(wi + 1 == NW) ? 0 : (wi + 1)];
    const uint32_t win = ptx::funnel_r(w0, w1, bo);
    constexpr uint32_t LMASK = 0xFFFu;
    const uint32_t s3 =  win                    & LMASK;
    const uint32_t s2 = (win >>  K3)            & LMASK;
    const uint32_t s1 = (win >> (K3 + K2))      & LMASK;
    const uint32_t s0 = (win >> (K3 + K2 + K1)) & LMASK;
    return (int32_t)(
        s_lut[0][cptc::xor128(s0, K0)] |
        s_lut[1][cptc::xor128(s1, K1)] |
        s_lut[2][cptc::xor128(s2, K2)] |
        s_lut[3][cptc::xor128(s3, K3)]
    );
}

template <int NW>
__device__ __forceinline__ void dense_cp_async_words(uint32_t* dst, const uint32_t* src, int lane) {
    if constexpr ((NW & 3) == 0) {
        constexpr int N4 = NW >> 2;
        if (lane < N4) ptx::cp_async16(dst + lane * 4, src + lane * 4);
    } else if constexpr ((NW & 1) == 0) {
        constexpr int N2 = NW >> 1;
        if (lane < N2) ptx::cp_async8(dst + lane * 2, src + lane * 2);
    } else {
        #pragma unroll
        for (int i = lane; i < NW; i += 32) ptx::cp_async4(dst + i, src + i);
    }
}

template <int NW, int STAGES>
__device__ __forceinline__ void dense_issue_tile(
    uint32_t (*ring)[8][NW], int slot, int warp, int lane,
    const uint32_t* row_ptr, int kt, int n_kt
) {
    if (kt < n_kt) {
        dense_cp_async_words<NW>(ring[slot][warp], row_ptr + (size_t)kt * NW, lane);
    }
}

template <int NW>
__device__ __forceinline__ void dense_issue_pair(
    uint32_t (*ring)[8][2][NW], int slot, int warp, int lane,
    const uint32_t* row_ptr, int pair_idx, int n_pairs
) {
    if (pair_idx < n_pairs) {
        const uint32_t* s0 = row_ptr + (size_t)(pair_idx * 2) * NW;
        dense_cp_async_words<NW>(ring[slot][warp][0], s0, lane);
        dense_cp_async_words<NW>(ring[slot][warp][1], s0 + NW, lane);
    }
}

// Inline helper: compute H128(x * su) -> per-64 INT8 inside dynamic SMEM
__device__ __forceinline__ void dense_prep_x_smem(
    const __half* __restrict__ x, const __half* __restrict__ su,
    int8_t* s_xi8, float* s_xsc, int cols, int warp, int lane
) {
    const int n_grp = cols >> 7;
    for (int grp = warp; grp < n_grp; grp += 8) {
        const int base = grp * 128;
        float v[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int idx = base + lane + k * 32;
            v[k] = __half2float(x[idx]) * __half2float(su[idx]);
        }
        had::warp_fwht128_scaled(v, lane, DENSE_INV_SQRT128);
        dense_quant64_i8(v[0], v[1], lane, base,      s_xi8, s_xsc);
        dense_quant64_i8(v[2], v[3], lane, base + 64, s_xi8, s_xsc);
    }
}

// Separate prep_x kernel (used for prefill GEMM and huge output.weight [262144, 3072])
__global__ void __launch_bounds__(256) cptc16_dense_prep_x_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ su,
    int8_t* __restrict__ x_i8,
    float* __restrict__ x_sc,
    int cols
) {
    const int t = blockIdx.x;
    const int grp = blockIdx.y * 8 + (threadIdx.x >> 5);
    const int n_grp = cols >> 7;
    if (grp >= n_grp) return;
    const int lane = threadIdx.x & 31;
    const int base = grp * 128;
    const __half* xt = x + (size_t)t * cols;
    int8_t* oi = x_i8 + (size_t)t * cols;
    float*  os = x_sc + (size_t)t * (cols >> 6);
    float v[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int idx = base + lane + k * 32;
        v[k] = __half2float(xt[idx]) * __half2float(su[idx]);
    }
    had::warp_fwht128_scaled(v, lane, DENSE_INV_SQRT128);
    dense_quant64_i8(v[0], v[1], lane, base,      oi, os);
    dense_quant64_i8(v[2], v[3], lane, base + 64, oi, os);
}

// Core 3-stage cp.async16 GEMV body for one 128-row output block.
template <typename OutT, int RID>
__device__ __forceinline__ void dense_gemv_block_body(
    const Cptc16Weight& w, int blk_row128,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_sc,
    OutT* __restrict__ y,
    const uint32_t (*s_lut)[128], uint32_t (*s_tile)[8][DenseRate<RID>::NW], float* s_y,
    int warp, int lane
) {
    using R = DenseRate<RID>;
    const int rt = blk_row128 * 8 + warp;
    const int n_kt = w.cols >> 4;
    const int lane_row  = lane & 15;
    const int lane_half = lane >> 4;
    const int q0  = lane_row * 4 + lane_half * 2;
    const int bp0 = (63 - q0) * R::B4;
    const int bp1 = bp0 - R::B4;

    const uint32_t* row_ptr = reinterpret_cast<const uint32_t*>(w.tiles) + (size_t)rt * n_kt * R::NW;
    const int32_t* xi = reinterpret_cast<const int32_t*>(x_i8);

    #pragma unroll
    for (int s = 0; s < DENSE_GEMV_STAGES - 1; ++s) {
        dense_issue_tile<R::NW, DENSE_GEMV_STAGES>(s_tile, s, warp, lane, row_ptr, s, n_kt);
        ptx::cp_async_commit();
    }

    float acc = 0.0f;
    int32_t iacc = 0;
    for (int kt = 0; kt < n_kt; ++kt) {
        ptx::cp_async_wait<DENSE_GEMV_STAGES - 2>();
        __syncwarp();
        const int np = kt + DENSE_GEMV_STAGES - 1;
        dense_issue_tile<R::NW, DENSE_GEMV_STAGES>(s_tile, np % DENSE_GEMV_STAGES, warp, lane, row_ptr, np, n_kt);
        ptx::cp_async_commit();

        const uint32_t* st = s_tile[kt % DENSE_GEMV_STAGES][warp];
        int32_t wp0 = dense_decode_quad_l12<R::K0, R::K1, R::K2, R::K3, R::NW>(st, bp0, s_lut);
        int32_t wp1 = dense_decode_quad_l12<R::K0, R::K1, R::K2, R::K3, R::NW>(st, bp1, s_lut);
        const int xbase = kt * 4 + lane_half * 2;
        iacc = ptx::sdot4(wp0, xi[xbase + 0], iacc);
        iacc = ptx::sdot4(wp1, xi[xbase + 1], iacc);
        if ((kt & 3) == 3) {
            acc = fmaf((float)iacc, x_sc[kt >> 2], acc);
            iacc = 0;
        }
    }
    ptx::cp_async_wait_all();

    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 16);
    if (lane_half == 0) s_y[warp * 16 + lane_row] = acc * DENSE_G_SCALE_128;
    __syncthreads();

    if (warp == 0) {
        const int row_base = blk_row128 * 128;
        float v[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) v[k] = s_y[lane + k * 32];
        had::warp_fwht128_scaled(v, lane, DENSE_INV_SQRT128);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int r = row_base + lane + k * 32;
            float val = v[k] * __half2float(w.sv[r]);
            if constexpr (sizeof(OutT) == 2) {
                y[r] = __float2half_rn(val);
            } else {
                y[r] = val;
            }
        }
    }
}

// Decode GEMV with pre-prepared global x_i8/x_sc (used for huge output.weight [262144, 3072])
template <typename OutT, int RID>
__global__ void __launch_bounds__(256) cptc16_dense_gemv_ext_kernel(
    Cptc16Weight w, const int8_t* __restrict__ x_i8, const float* __restrict__ x_sc,
    OutT* __restrict__ y
) {
    using R = DenseRate<RID>;
    __shared__ uint32_t s_lut[4][128];
    __shared__ __align__(16) uint32_t s_tile[DENSE_GEMV_STAGES][8][R::NW];
    __shared__ float s_y[128];
    const int tid = threadIdx.x;
    if (tid < 128) {
        uint32_t b = (uint32_t)(uint8_t)c_DENSE_T128[tid];
        s_lut[0][tid] = b; s_lut[1][tid] = b << 8; s_lut[2][tid] = b << 16; s_lut[3][tid] = b << 24;
    }
    __syncthreads();
    dense_gemv_block_body<OutT, RID>(
        w, blockIdx.x, x_i8, x_sc, y,
        s_lut, s_tile, s_y, tid >> 5, tid & 31);
}

// Decode GEMV with FUSED in-CTA SMEM prep_x (1 kernel launch per matrix, ZERO global x_i8!)
template <typename OutT, int RID>
__global__ void __launch_bounds__(256) cptc16_dense_gemv_fused_kernel(
    Cptc16Weight w, const __half* __restrict__ x,
    OutT* __restrict__ y
) {
    using R = DenseRate<RID>;
    extern __shared__ uint8_t dyn_smem[];
    int8_t* s_xi8 = reinterpret_cast<int8_t*>(dyn_smem);
    float*  s_xsc = reinterpret_cast<float*>(dyn_smem + w.cols);
    __shared__ uint32_t s_lut[4][128];
    __shared__ __align__(16) uint32_t s_tile[DENSE_GEMV_STAGES][8][R::NW];
    __shared__ float s_y[128];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (tid < 128) {
        uint32_t b = (uint32_t)(uint8_t)c_DENSE_T128[tid];
        s_lut[0][tid] = b; s_lut[1][tid] = b << 8; s_lut[2][tid] = b << 16; s_lut[3][tid] = b << 24;
    }
    dense_prep_x_smem(x, w.su, s_xi8, s_xsc, w.cols, warp, lane);
    __syncthreads();
    dense_gemv_block_body<OutT, RID>(
        w, blockIdx.x, s_xi8, s_xsc, y,
        s_lut, s_tile, s_y, warp, lane);
}

// Prefill Tensor Core GEMM (mma.m16n8k32.s8, NTOK=64 per CTA)
// SMEM at NW=48: s_lut 2KB + s_tile 6KB + s_a 4.5KB + s_y 32KB = 44.5KB <= 48KB!
template <typename OutT, int RID>
__global__ void __launch_bounds__(256) cptc16_dense_gemm_tc_kernel(
    Cptc16Weight w,
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_sc,
    OutT* __restrict__ y,
    int T
) {
    using R = DenseRate<RID>;
    constexpr int NTILES = 8; // 64 tokens
    __shared__ uint32_t s_lut[4][128];
    __shared__ __align__(16) uint32_t s_tile[2][8][2][R::NW];
    __shared__ __align__(16) uint8_t s_a[8][16 * 36];
    __shared__ float s_y[64][128];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (tid < 128) {
        uint32_t b = (uint32_t)(uint8_t)c_DENSE_T128[tid];
        s_lut[0][tid] = b; s_lut[1][tid] = b << 8; s_lut[2][tid] = b << 16; s_lut[3][tid] = b << 24;
    }
    __syncthreads();

    const int row_base = blockIdx.x * 128;
    const int rt = blockIdx.x * 8 + warp;
    const int t0 = blockIdx.y * 64;
    const int nt_valid = min(64, T - t0);
    const int n_kt = w.cols >> 4;
    const int n_pairs = n_kt >> 1;
    const int n_sc = w.cols >> 6;

    const int lane_row  = lane & 15;
    const int lane_half = lane >> 4;
    const int q0  = lane_row * 4 + lane_half * 2;
    const int bp0 = (63 - q0) * R::B4;
    const int bp1 = bp0 - R::B4;

    const uint32_t* row_ptr = reinterpret_cast<const uint32_t*>(w.tiles) + (size_t)rt * n_kt * R::NW;
    uint8_t* wa = s_a[warp];
    const int off0 = lane_row * 36 + lane_half * 8;
    const int off1 = off0 + 16;

    TileAcc<NTILES> acc;
    acc.clear();

    dense_issue_pair<R::NW>(s_tile, 0, warp, lane, row_ptr, 0, n_pairs);
    ptx::cp_async_commit();
    for (int pair = 0; pair < n_pairs; ++pair) {
        if (pair + 1 < n_pairs) {
            dense_issue_pair<R::NW>(s_tile, (pair + 1) & 1, warp, lane, row_ptr, pair + 1, n_pairs);
        }
        ptx::cp_async_commit();
        ptx::cp_async_wait<1>();
        __syncwarp();
        const int slot = pair & 1;

        const int32_t wp0a = dense_decode_quad_l12<R::K0, R::K1, R::K2, R::K3, R::NW>(s_tile[slot][warp][0], bp0, s_lut);
        const int32_t wp1a = dense_decode_quad_l12<R::K0, R::K1, R::K2, R::K3, R::NW>(s_tile[slot][warp][0], bp1, s_lut);
        const int32_t wp0b = dense_decode_quad_l12<R::K0, R::K1, R::K2, R::K3, R::NW>(s_tile[slot][warp][1], bp0, s_lut);
        const int32_t wp1b = dense_decode_quad_l12<R::K0, R::K1, R::K2, R::K3, R::NW>(s_tile[slot][warp][1], bp1, s_lut);
        *reinterpret_cast<uint32_t*>(wa + off0)     = (uint32_t)wp0a;
        *reinterpret_cast<uint32_t*>(wa + off0 + 4) = (uint32_t)wp1a;
        *reinterpret_cast<uint32_t*>(wa + off1)     = (uint32_t)wp0b;
        *reinterpret_cast<uint32_t*>(wa + off1 + 4) = (uint32_t)wp1b;
        __syncwarp();

        acc.mma(wa, x_i8 + (size_t)t0 * w.cols + pair * 32, w.cols, nt_valid, (pair & 1) == 0);
        if (pair & 1)
            acc.fold(x_sc + (size_t)t0 * n_sc + (pair >> 1), n_sc, nt_valid);
    }
    ptx::cp_async_wait_all();

    acc.store(s_y, warp, nt_valid, DENSE_G_SCALE_128);
    __syncthreads();

    for (int g = warp; g < nt_valid; g += 8) {
        float v[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) v[k] = s_y[g][lane + k * 32];
        had::warp_fwht128_scaled(v, lane, DENSE_INV_SQRT128);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int r = row_base + lane + k * 32;
            float val = v[k] * __half2float(w.sv[r]);
            if constexpr (sizeof(OutT) == 2) {
                y[(size_t)(t0 + g) * w.rows + r] = __float2half_rn(val);
            } else {
                y[(size_t)(t0 + g) * w.rows + r] = val;
            }
        }
    }
}

template <typename OutT>
static void dispatch_gemv(
    const Cptc16Weight& w, const __half* x, OutT* y,
    int8_t* d_xi8, float* d_xsc, cudaStream_t s
) {
    const int grid = w.rows >> 7;
    if (w.rows > 16384) {
        dim3 pgrid(1, ((w.cols >> 7) + 7) / 8);
        cptc16_dense_prep_x_kernel<<<pgrid, 256, 0, s>>>(x, w.su, d_xi8, d_xsc, w.cols);
        switch (w.rate_id) {
            case 9:  cptc16_dense_gemv_ext_kernel<OutT, 9> <<<grid, 256, 0, s>>>(w, d_xi8, d_xsc, y); break;
            case 10: cptc16_dense_gemv_ext_kernel<OutT, 10><<<grid, 256, 0, s>>>(w, d_xi8, d_xsc, y); break;
            case 11: cptc16_dense_gemv_ext_kernel<OutT, 11><<<grid, 256, 0, s>>>(w, d_xi8, d_xsc, y); break;
            case 12: cptc16_dense_gemv_ext_kernel<OutT, 12><<<grid, 256, 0, s>>>(w, d_xi8, d_xsc, y); break;
            default: cptc16_dense_gemv_ext_kernel<OutT, 13><<<grid, 256, 0, s>>>(w, d_xi8, d_xsc, y); break;
        }
        return;
    }
    const size_t smem = (size_t)w.cols + (size_t)(w.cols >> 6) * sizeof(float);
    switch (w.rate_id) {
        case 9:  cptc16_dense_gemv_fused_kernel<OutT, 9> <<<grid, 256, smem, s>>>(w, x, y); break;
        case 10: cptc16_dense_gemv_fused_kernel<OutT, 10><<<grid, 256, smem, s>>>(w, x, y); break;
        case 11: cptc16_dense_gemv_fused_kernel<OutT, 11><<<grid, 256, smem, s>>>(w, x, y); break;
        case 12: cptc16_dense_gemv_fused_kernel<OutT, 12><<<grid, 256, smem, s>>>(w, x, y); break;
        default: cptc16_dense_gemv_fused_kernel<OutT, 13><<<grid, 256, smem, s>>>(w, x, y); break;
    }
}

template <typename OutT>
static void dispatch_gemm(
    const Cptc16Weight& w, const __half* x, OutT* y, int T,
    int8_t* d_xi8, float* d_xsc, cudaStream_t s
) {
    if (T <= 0) return;
    if (T == 1) {
        dispatch_gemv<OutT>(w, x, y, d_xi8, d_xsc, s);
        return;
    }
    const int n_grp_blk = ((w.cols >> 7) + 7) / 8;
    const int r_blk = w.rows >> 7;
    for (int ts = 0; ts < T; ts += DENSE_TILE_CHUNK) {
        const int nt = std::min(DENSE_TILE_CHUNK, T - ts);
        const __half* xs = x + (size_t)ts * w.cols;
        OutT* ys = y + (size_t)ts * w.rows;
        dim3 pgrid(nt, n_grp_blk);
        cptc16_dense_prep_x_kernel<<<pgrid, 256, 0, s>>>(xs, w.su, d_xi8, d_xsc, w.cols);
        dim3 grid(r_blk, (nt + 63) / 64);
        switch (w.rate_id) {
            case 9:  cptc16_dense_gemm_tc_kernel<OutT, 9> <<<grid, 256, 0, s>>>(w, d_xi8, d_xsc, ys, nt); break;
            case 10: cptc16_dense_gemm_tc_kernel<OutT, 10><<<grid, 256, 0, s>>>(w, d_xi8, d_xsc, ys, nt); break;
            case 11: cptc16_dense_gemm_tc_kernel<OutT, 11><<<grid, 256, 0, s>>>(w, d_xi8, d_xsc, ys, nt); break;
            case 12: cptc16_dense_gemm_tc_kernel<OutT, 12><<<grid, 256, 0, s>>>(w, d_xi8, d_xsc, ys, nt); break;
            default: cptc16_dense_gemm_tc_kernel<OutT, 13><<<grid, 256, 0, s>>>(w, d_xi8, d_xsc, ys, nt); break;
        }
    }
}

} // namespace

void cptc16_linear(
    const Cptc16Weight& w, const __half* x, __half* y, int T,
    int8_t* d_xi8, float* d_xsc, cudaStream_t s
) {
    dispatch_gemm<__half>(w, x, y, T, d_xi8, d_xsc, s);
}

void cptc16_linear(
    const Cptc16Weight& w, const __half* x, float* y, int T,
    int8_t* d_xi8, float* d_xsc, cudaStream_t s
) {
    dispatch_gemm<float>(w, x, y, T, d_xi8, d_xsc, s);
}

} // namespace trex
