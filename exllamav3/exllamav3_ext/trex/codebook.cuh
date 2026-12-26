#pragma once
// NCQ-v2-CPTC16 codebook and bit-extraction helpers shared by GPU and CPU kernels.
//
// The codebook follows exllamav3's portability guidance (see THIRD_PARTY_NOTICES.md):
//   * plain `x * w` multiplies (no forced inline `mad.lo`; faster on CUDA 12.9+)
//   * `__dp4a`-based byte sums (no `vabsdiff4`, which is emulated on Blackwell sm_120)
// The CPTC16 T128 table has exact antisymmetry T[127 - i] = -T[i] (64 magnitudes).

#include <cstdint>

#if defined(__CUDACC__)
#define TREX_CPTC_HD __host__ __device__
#else
#define TREX_CPTC_HD
#endif

#define TREX_CPTC_T128_I8_VALUES \
    -127, -108,  -99,  -92,  -86,  -82,  -78,  -75,  -72,  -69,  -66,  -64,  -62,  -60,  -58,  -56, \
     -54,  -52,  -51,  -49,  -47,  -46,  -44,  -43,  -42,  -40,  -39,  -38,  -36,  -35,  -34,  -33, \
     -32,  -30,  -29,  -28,  -27,  -26,  -25,  -24,  -23,  -22,  -21,  -20,  -19,  -18,  -17,  -16, \
     -15,  -14,  -13,  -12,  -11,  -10,   -9,   -8,   -7,   -6,   -5,   -4,   -3,   -2,   -1,    0, \
       0,    1,    2,    3,    4,    5,    6,    7,    8,    9,   10,   11,   12,   13,   14,   15, \
      16,   17,   18,   19,   20,   21,   22,   23,   24,   25,   26,   27,   28,   29,   30,   32, \
      33,   34,   35,   36,   38,   39,   40,   42,   43,   44,   46,   47,   49,   51,   52,   54, \
      56,   58,   60,   62,   64,   66,   69,   72,   75,   78,   82,   86,   92,   99,  108,  127

#define TREX_CPTC_KTAB_VALUES \
    {2,1,2,1}, {2,2,2,1}, {2,2,2,2}, \
    {3,2,2,2}, {3,2,3,2}, {3,3,3,2}, \
    {3,3,3,3}, {4,3,3,3}, {4,3,4,3}, \
    {4,4,4,4}, {5,4,4,4}, {5,4,5,4}, \
    {5,5,5,5}, {6,6,6,6}

namespace trex {
namespace cptc {

inline constexpr int8_t  T128_I8[128] = { TREX_CPTC_T128_I8_VALUES };
inline constexpr uint8_t KTAB[14][4]  = { TREX_CPTC_KTAB_VALUES };

// Device-side constant copies (define TREX_CPTC_DEFINE_CONSTANTS in exactly one .cu).
#ifdef TREX_CPTC_DEFINE_CONSTANTS
__device__ __constant__ int8_t  c_CPTC_T128_I8[128] = { TREX_CPTC_T128_I8_VALUES };
__device__ __constant__ uint8_t c_CPTC_KTAB[14][4]  = { TREX_CPTC_KTAB_VALUES };
#endif

// Plain constant multiply. Older exllamav3 builds forced this through inline
// `mad.lo.u32` on sm_86; modern CUDA lowers a plain multiply faster, so we keep
// the plain form (portable across sm_80..sm_120).
TREX_CPTC_HD inline uint32_t mul_const_u32(uint32_t x, uint32_t w) {
    return x * w;
}

// 1-IMAD XOR hash: maps an L-bit state to a 7-bit codebook index.
TREX_CPTC_HD inline uint32_t xor128(uint32_t s, int K) {
    uint32_t h = s >> K;
    h = mul_const_u32(h, 0x9E3779B1u);
    return ((s << (7 - K)) ^ (h >> 25)) & 127u;
}

// Byte-sum of a 32-bit word in 4 lanes; __dp4a replaces vabsdiff4 on Blackwell.
#if defined(__CUDA_ARCH__)
__device__ inline uint32_t bytesum_u32(uint32_t x) {
    return static_cast<uint32_t>(__dp4a(static_cast<int32_t>(x), 0x01010101, 0));
}
#endif

inline int32_t lut128(uint32_t s, int K) {
    return static_cast<int32_t>(T128_I8[xor128(s, K)]);
}

} // namespace cptc

#ifdef TREX_CPTC_DEFINE_CONSTANTS
using cptc::c_CPTC_T128_I8;
using cptc::c_CPTC_KTAB;
#endif

} // namespace trex

#undef TREX_CPTC_T128_I8_VALUES
#undef TREX_CPTC_KTAB_VALUES
