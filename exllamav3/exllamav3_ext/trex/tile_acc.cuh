#pragma once
// The tile product of the grouped-expert and prefill kernels: one warp's 16 rows of
//
//     Y[16][tokens] = sum over 64-column blocks of  (A[16][64] x B[64][tokens], int8 -> int32) * block scale of token
//
// A is the decoded tiles, B the tokens' rotated int8 activations. The kernels feed A one tile pair (32 columns) at a
// time through the warp's scratch `wa` (16 rows of 32 int8, TREX_WA_STRIDE bytes apart) and B as the int8 rows of
// the run: `rows` points at columns k0 .. k0 + 31 of the first token's row, token t at rows + t * stride.
//
// Which lane holds which output depends on the matrix instruction, so all of that lives here:
//   NVIDIA         mma.m16n8k32.s8: rows g and g + 8, tokens 2t and 2t + 1 of each group of 8 (g = lane / 4, t = lane % 4)
//   RDNA2          the same ownership, each output a chain of v_dot4
//   RDNA3 / RDNA4  WMMA 16x16x16: row lane % 16, 8 of the 16 tokens of each 16-wide tile

#include "platform.cuh"

#define TREX_WA_STRIDE 36

namespace trex {

#if TREX_AMD && TREX_WMMA

// Operand words per lane: 16 int8 (gfx11) or 8 int8 (gfx12) of a row of A / a column of B
constexpr int TREX_FRAG_WORDS = TREX_WMMA_GFX12 ? 2 : 4;

struct alignas(4 * TREX_FRAG_WORDS) FragI8 { int w[TREX_FRAG_WORDS]; };

#if defined(TREX_EMULATE_AMD)

struct FragC {
    int v[8];
    __device__ __forceinline__ void clear() {
        #pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = 0;
    }
    __device__ __forceinline__ int operator[](int i) const { return v[i]; }
};

// Column (of the 16x16 result) of element i of lane `lane`
__device__ __forceinline__ int frag_c_col(int lane, int i) {
    return TREX_WMMA_GFX12 ? i + 8 * (lane >> 4) : 2 * i + (lane >> 4);
}

// C += A B. Lane l holds row l % 16 of A and column l % 16 of B: all 16 k on gfx11, k = 8 (l / 16) .. + 7 on gfx12
__device__ __forceinline__ void wmma_i8(FragC& c, const FragI8& a, const FragI8& b) {
    const int lane = threadIdx.x & 31;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int col = frag_c_col(lane, i);
        int s = 0;
    #if TREX_WMMA_GFX12
        #pragma unroll
        for (int h = 0; h < 2; ++h)
            #pragma unroll
            for (int j = 0; j < 2; ++j)
                s = __dp4a(static_cast<int>(__shfl_sync(0xFFFFFFFFu, a.w[j], (lane & 15) + 16 * h)),
                           static_cast<int>(__shfl_sync(0xFFFFFFFFu, b.w[j], col + 16 * h)), s);
    #else
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            s = __dp4a(a.w[j], static_cast<int>(__shfl_sync(0xFFFFFFFFu, b.w[j], col)), s);
    #endif
        c.v[i] += s;
    }
}

#else

using FragC = WmmaFragC_i32;

__device__ __forceinline__ int frag_c_col(int lane, int i) {
    return rdna_wmma::frag_c_col(lane, i);
}

__device__ __forceinline__ void wmma_i8(FragC& c, const FragI8& a, const FragI8& b) {
    WmmaFragA_i8 fa;
    WmmaFragB_i8 fb;
    fa.data = __builtin_bit_cast(decltype(fa.data), a);
    fb.data = __builtin_bit_cast(decltype(fb.data), b);
    rdna_wmma::mma_sync_i8<true, true>(c, fa, fb);
}

#endif

template <int NTILES>      // groups of 8 tokens
struct TileAcc {
    static constexpr int N16 = (NTILES + 1) / 2;
    FragC c[N16];
    float sum[N16][8];

    __device__ __forceinline__ void clear() {
        #pragma unroll
        for (int m = 0; m < N16; ++m) {
            c[m].clear();
            #pragma unroll
            for (int i = 0; i < 8; ++i) sum[m][i] = 0.0f;
        }
    }

    __device__ __forceinline__ void mma(const uint8_t* wa, const int8_t* rows, size_t stride, int n_tok, bool reset) {
        const int lane = threadIdx.x & 31;
        const int r = lane & 15;
        const int k0 = TREX_WMMA_GFX12 ? 8 * (lane >> 4) : 0;
        FragI8 a[2];
        #pragma unroll
        for (int h = 0; h < 2; ++h)
            #pragma unroll
            for (int j = 0; j < TREX_FRAG_WORDS; ++j)
                a[h].w[j] = *reinterpret_cast<const int*>(wa + r * TREX_WA_STRIDE + h * 16 + k0 + 4 * j);
        #pragma unroll
        for (int m = 0; m < N16; ++m) {
            const int tok = m * 16 + r;
            if (reset) c[m].clear();
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                FragI8 b;
                #pragma unroll
                for (int j = 0; j < TREX_FRAG_WORDS; ++j)
                    b.w[j] = (tok < n_tok)
                        ? *reinterpret_cast<const int*>(rows + (size_t) tok * stride + h * 16 + k0 + 4 * j) : 0;
                wmma_i8(c[m], a[h], b);
            }
        }
    }

    // sc: this block's scale of the first token, token t's at sc[t * sc_stride]
    __device__ __forceinline__ void fold(const float* sc, size_t sc_stride, int n_tok) {
        const int lane = threadIdx.x & 31;
        #pragma unroll
        for (int m = 0; m < N16; ++m)
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int tok = m * 16 + frag_c_col(lane, i);
                const float s = (tok < n_tok) ? sc[(size_t) tok * sc_stride] : 0.0f;
                sum[m][i] = fmaf((float) c[m][i], s, sum[m][i]);
            }
    }

    __device__ __forceinline__ void store(float (*s_y)[128], int warp, int n_tok, float scale) const {
        const int lane = threadIdx.x & 31;
        #pragma unroll
        for (int m = 0; m < N16; ++m)
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int tok = m * 16 + frag_c_col(lane, i);
                if (tok < n_tok) s_y[tok][warp * 16 + (lane & 15)] = sum[m][i] * scale;
            }
    }
};

#else

template <int NTILES>      // groups of 8 tokens
struct TileAcc {
    int32_t c[NTILES][4];  // rows g, g + 8 by tokens 2t, 2t + 1 of the group: (g,2t) (g,2t+1) (g+8,2t) (g+8,2t+1)
    float sum[NTILES][4];

    __device__ __forceinline__ void clear() {
        #pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) sum[nt][0] = sum[nt][1] = sum[nt][2] = sum[nt][3] = 0.0f;
    }

    __device__ __forceinline__ void mma(const uint8_t* wa, const int8_t* rows, size_t stride, int n_tok, bool reset) {
        const int lane = threadIdx.x & 31;
        const int g = lane >> 2;
        const int t = lane & 3;
    #if TREX_AMD
        // RDNA2: the two whole rows of A this lane's outputs need, once for all token groups
        int a0[8], a1[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            a0[j] = *reinterpret_cast<const int*>(wa + g * TREX_WA_STRIDE + 4 * j);
            a1[j] = *reinterpret_cast<const int*>(wa + (g + 8) * TREX_WA_STRIDE + 4 * j);
        }
        #pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            if (reset) c[nt][0] = c[nt][1] = c[nt][2] = c[nt][3] = 0;
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                const int tok = nt * 8 + 2 * t + n;
                if (tok >= n_tok) continue;
                const int* b = reinterpret_cast<const int*>(rows + (size_t) tok * stride);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int bj = b[j];
                    c[nt][n]     = ptx::sdot4(a0[j], bj, c[nt][n]);
                    c[nt][2 + n] = ptx::sdot4(a1[j], bj, c[nt][2 + n]);
                }
            }
        }
    #else
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(wa + (g + 0) * TREX_WA_STRIDE + t * 4);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(wa + (g + 8) * TREX_WA_STRIDE + t * 4);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(wa + (g + 0) * TREX_WA_STRIDE + 16 + t * 4);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(wa + (g + 8) * TREX_WA_STRIDE + 16 + t * 4);
        #pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int tok = nt * 8 + g;
            uint32_t b0 = 0u, b1 = 0u;
            if (tok < n_tok) {
                const int8_t* row = rows + (size_t) tok * stride;
                b0 = *reinterpret_cast<const uint32_t*>(row + t * 4);
                b1 = *reinterpret_cast<const uint32_t*>(row + 16 + t * 4);
            }
            if (reset) c[nt][0] = c[nt][1] = c[nt][2] = c[nt][3] = 0;
            ptx::mma_s8_m16n8k32(c[nt][0], c[nt][1], c[nt][2], c[nt][3], a0, a1, a2, a3, b0, b1);
        }
    #endif
    }

    // sc: this block's scale of the first token, token t's at sc[t * sc_stride]
    __device__ __forceinline__ void fold(const float* sc, size_t sc_stride, int n_tok) {
        const int t = threadIdx.x & 3;
        #pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int tokA = nt * 8 + 2 * t;
            const int tokB = tokA + 1;
            const float scA = (tokA < n_tok) ? sc[(size_t) tokA * sc_stride] : 0.0f;
            const float scB = (tokB < n_tok) ? sc[(size_t) tokB * sc_stride] : 0.0f;
            sum[nt][0] = fmaf((float) c[nt][0], scA, sum[nt][0]);
            sum[nt][1] = fmaf((float) c[nt][1], scB, sum[nt][1]);
            sum[nt][2] = fmaf((float) c[nt][2], scA, sum[nt][2]);
            sum[nt][3] = fmaf((float) c[nt][3], scB, sum[nt][3]);
        }
    }

    __device__ __forceinline__ void store(float (*s_y)[128], int warp, int n_tok, float scale) const {
        const int lane = threadIdx.x & 31;
        const int g = lane >> 2;
        const int t = lane & 3;
        #pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int tokA = nt * 8 + 2 * t;
            const int tokB = tokA + 1;
            if (tokA < n_tok) {
                s_y[tokA][warp * 16 + g]     = sum[nt][0] * scale;
                s_y[tokA][warp * 16 + g + 8] = sum[nt][2] * scale;
            }
            if (tokB < n_tok) {
                s_y[tokB][warp * 16 + g]     = sum[nt][1] * scale;
                s_y[tokB][warp * 16 + g + 8] = sum[nt][3] * scale;
            }
        }
    }
};

#endif

} // namespace trex
