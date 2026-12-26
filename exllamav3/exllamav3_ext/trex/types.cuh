#pragma once
#include <cuda_fp16.h>
#include <cstdint>

namespace trex {

struct Cptc16Weight {
    const uint8_t* tiles = nullptr; // [rows/16, cols/16, NW] uint32
    const __half*  su    = nullptr; // [cols] fp16
    const __half*  sv    = nullptr; // [rows] fp16
    int rows = 0;
    int cols = 0;
    int rate_id = 0;
    int l_bits = 12;
    bool valid() const { return tiles != nullptr; }
};

struct ExpertDescV2W1 {
    const uint8_t* tiles = nullptr; // [256, 48, NW] uint32
    const __half*  su    = nullptr; // [768] fp16
    const __half*  sv    = nullptr; // [4096] fp16
    int rate_id = 0;
    int l_bits  = 12;
    int tok_idx = 0;
};

struct ExpertDescV2W2 {
    const uint8_t* tiles = nullptr; // [48, 256, NW] uint32
    const __half*  su    = nullptr; // [4096] fp16
    const __half*  sv    = nullptr; // [768] fp16
    int rate_id = 0;
    int l_bits  = 12;
};

struct RunV2 {
    int32_t job_start = 0;
    int32_t job_count = 1;
};

} // namespace trex
