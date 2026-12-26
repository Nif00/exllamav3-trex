#pragma once

#include <ATen/Tensor.h>
#include <cstdint>

// y = x @ W^T for one CPTC16 matrix. x: fp16 [T, cols], y: fp16 or fp32 [T, rows].
// work_i8 / work_sc hold the rotated, int8-quantized input: [min(T, 64) * cols] and [min(T, 64) * cols / 64]
void trex_linear(
    at::Tensor x,
    at::Tensor tiles,
    at::Tensor su,
    at::Tensor sv,
    int rate_id,
    int l_bits,
    at::Tensor y,
    at::Tensor work_i8,
    at::Tensor work_sc
);

// GPU scratch bytes trex_moe_experts needs for n_jobs (token, expert) pairs
int64_t trex_moe_workspace_size(int64_t n_jobs);

// y2[j] = W2[e] @ relu2(W1[e] @ latent[job_tok[j]]), e = job_expert[j].
// latent: fp16 [T, 768]. job_tok, job_expert: int32 on host, jobs sorted by expert.
// experts: int64 on host [n_experts, 9]: byte offsets into slabs of w1 tiles / su / sv and w2 tiles / su / sv,
// then w1 rate_id, w2 rate_id, l_bits. y2: fp32 [n_jobs, 768]
void trex_moe_experts(
    at::Tensor latent,
    at::Tensor job_tok,
    at::Tensor job_expert,
    at::Tensor experts,
    at::Tensor slabs,
    at::Tensor y2,
    at::Tensor work
);
