// Torch-facing entry points for the T-REX CPTC16 kernels

#include <ATen/Tensor.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <vector>

#include "types.cuh"
#include "trex.cuh"

namespace trex {

void cptc16_linear(const Cptc16Weight& w, const __half* x, __half* y, int T,
                   int8_t* d_xi8, float* d_xsc, cudaStream_t s);
void cptc16_linear(const Cptc16Weight& w, const __half* x, float* y, int T,
                   int8_t* d_xi8, float* d_xsc, cudaStream_t s);

void launch_cptc16_prep_x_rht_q64(
    const __half* lat_in, const ExpertDescV2W1* descs,
    int8_t* x_i8, float* x_sc, int n_jobs, cudaStream_t s);
void launch_cptc16_fused_w1_grouped(
    const ExpertDescV2W1* descs1, const ExpertDescV2W2* descs2,
    const RunV2* runs, int n_runs,
    const int8_t* x_i8, const float* x_sc,
    int8_t* h_i8, float* h_sc, cudaStream_t s);
void launch_cptc16_fused_w2_grouped(
    const ExpertDescV2W2* descs2, const RunV2* runs, int n_runs,
    const int8_t* h_i8, const float* h_sc, float* y2_out, cudaStream_t s);

} // namespace trex

namespace {

constexpr int64_t LATENT = 768;
constexpr int64_t HIDDEN = 4096;
constexpr int64_t RUN_MAX = 32;

int64_t align_up(int64_t x) { return (x + 255) & ~int64_t(255); }

struct MoeLayout {
    int64_t descs1, descs2, runs, x_i8, x_sc, h_i8, h_sc, total;

    explicit MoeLayout(int64_t n) {
        int64_t at = 0;
        auto take = [&at](int64_t bytes) { int64_t o = at; at += align_up(bytes); return o; };
        descs1 = take(n * (int64_t)sizeof(trex::ExpertDescV2W1));
        descs2 = take(n * (int64_t)sizeof(trex::ExpertDescV2W2));
        runs = take(n * (int64_t)sizeof(trex::RunV2));
        x_i8 = take(n * LATENT);
        x_sc = take(n * (LATENT / 64) * (int64_t)sizeof(float));
        h_i8 = take(n * HIDDEN);
        h_sc = take(n * (HIDDEN / 64) * (int64_t)sizeof(float));
        total = at;
    }
};

} // namespace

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
) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type() == at::kHalf && x.dim() == 2,
                "trex_linear: x must be a contiguous fp16 [T, cols] CUDA tensor");
    TORCH_CHECK(y.is_cuda() && y.is_contiguous() && y.dim() == 2 && y.size(0) == x.size(0),
                "trex_linear: y must be a contiguous [T, rows] CUDA tensor");
    const int64_t T = x.size(0);
    const int64_t cols = x.size(1);
    const int64_t rows = y.size(1);
    TORCH_CHECK(rows % 128 == 0 && cols % 128 == 0, "trex_linear: dimensions must be multiples of 128");
    TORCH_CHECK(rate_id >= 9 && rate_id <= 13 && l_bits == 12,
                "trex_linear: unsupported CPTC16 rate_id ", rate_id, " / l_bits ", l_bits);
    const int b4[5] = {16, 17, 18, 20, 24};
    TORCH_CHECK(tiles.numel() == (rows / 16) * (cols / 16) * (2 * b4[rate_id - 9]) * 4,
                "trex_linear: tile buffer doesn't match the matrix shape and rate");
    TORCH_CHECK(su.numel() == cols && sv.numel() == rows, "trex_linear: su / sv shape mismatch");
    const int64_t n = std::min<int64_t>(T, 64);
    TORCH_CHECK(work_i8.numel() >= n * cols && work_sc.numel() >= n * cols / 64,
                "trex_linear: work buffers too small");

    trex::Cptc16Weight w;
    w.tiles = tiles.data_ptr<uint8_t>();
    w.su = reinterpret_cast<const __half*>(su.data_ptr<at::Half>());
    w.sv = reinterpret_cast<const __half*>(sv.data_ptr<at::Half>());
    w.rows = (int)rows;
    w.cols = (int)cols;
    w.rate_id = rate_id;
    w.l_bits = l_bits;

    cudaStream_t s = at::cuda::getCurrentCUDAStream().stream();
    const __half* px = reinterpret_cast<const __half*>(x.data_ptr<at::Half>());
    int8_t* xi = work_i8.data_ptr<int8_t>();
    float* xs = work_sc.data_ptr<float>();
    if (y.scalar_type() == at::kHalf) {
        trex::cptc16_linear(w, px, reinterpret_cast<__half*>(y.data_ptr<at::Half>()), (int)T, xi, xs, s);
    } else {
        TORCH_CHECK(y.scalar_type() == at::kFloat, "trex_linear: y must be fp16 or fp32");
        trex::cptc16_linear(w, px, y.data_ptr<float>(), (int)T, xi, xs, s);
    }
}

int64_t trex_moe_workspace_size(int64_t n_jobs) {
    return MoeLayout(n_jobs).total;
}

void trex_moe_experts(
    at::Tensor latent,
    at::Tensor job_tok,
    at::Tensor job_expert,
    at::Tensor experts,
    at::Tensor slabs,
    at::Tensor y2,
    at::Tensor work
) {
    const int64_t n = job_tok.numel();
    if (n == 0) return;
    TORCH_CHECK(latent.is_cuda() && latent.is_contiguous() && latent.scalar_type() == at::kHalf &&
                latent.dim() == 2 && latent.size(1) == LATENT,
                "trex_moe_experts: latent must be a contiguous fp16 [T, 768] CUDA tensor");
    TORCH_CHECK(job_tok.device().is_cpu() && job_tok.scalar_type() == at::kInt && job_tok.is_contiguous() &&
                job_expert.device().is_cpu() && job_expert.scalar_type() == at::kInt && job_expert.is_contiguous() &&
                job_expert.numel() == n, "trex_moe_experts: job arrays must be int32 host vectors");
    TORCH_CHECK(experts.device().is_cpu() && experts.scalar_type() == at::kLong && experts.is_contiguous() &&
                experts.dim() == 2 && experts.size(1) == 9, "trex_moe_experts: experts must be int64 [E, 9]");
    TORCH_CHECK(y2.is_cuda() && y2.is_contiguous() && y2.scalar_type() == at::kFloat &&
                y2.numel() == n * LATENT, "trex_moe_experts: y2 must be fp32 [n_jobs, 768]");
    const MoeLayout layout(n);
    TORCH_CHECK(work.is_cuda() && work.numel() >= layout.total, "trex_moe_experts: work buffer too small");

    const uint8_t* slab = slabs.data_ptr<uint8_t>();
    const int64_t slab_bytes = slabs.numel();
    const int64_t n_experts = experts.size(0);
    const int64_t n_tok = latent.size(0);
    const int32_t* tok = job_tok.data_ptr<int32_t>();
    const int32_t* exp = job_expert.data_ptr<int32_t>();
    const int64_t* table = experts.data_ptr<int64_t>();

    std::vector<trex::ExpertDescV2W1> d1(n);
    std::vector<trex::ExpertDescV2W2> d2(n);
    std::vector<trex::RunV2> runs;
    for (int64_t j = 0; j < n; ++j) {
        const int64_t e = exp[j];
        TORCH_CHECK(e >= 0 && e < n_experts && tok[j] >= 0 && tok[j] < n_tok,
                    "trex_moe_experts: job index out of range");
        const int64_t* r = table + e * 9;
        for (int c = 0; c < 6; ++c)
            TORCH_CHECK(r[c] >= 0 && r[c] < slab_bytes, "trex_moe_experts: expert offset outside slab buffer");
        const int rid1 = (int)r[6], rid2 = (int)r[7], l_bits = (int)r[8];
        TORCH_CHECK(rid1 >= 0 && rid1 <= 8 && rid2 >= 0 && rid2 <= 8 && (l_bits == 12 || l_bits == 14),
                    "trex_moe_experts: unsupported expert rate / l_bits");
        d1[j].tiles = slab + r[0];
        d1[j].su = reinterpret_cast<const __half*>(slab + r[1]);
        d1[j].sv = reinterpret_cast<const __half*>(slab + r[2]);
        d1[j].rate_id = rid1;
        d1[j].l_bits = l_bits;
        d1[j].tok_idx = tok[j];
        d2[j].tiles = slab + r[3];
        d2[j].su = reinterpret_cast<const __half*>(slab + r[4]);
        d2[j].sv = reinterpret_cast<const __half*>(slab + r[5]);
        d2[j].rate_id = rid2;
        d2[j].l_bits = l_bits;
        if (runs.empty() || exp[j - 1] != e || runs.back().job_count == RUN_MAX) {
            trex::RunV2 run;
            run.job_start = (int32_t)j;
            run.job_count = 1;
            runs.push_back(run);
        } else {
            runs.back().job_count++;
        }
    }

    cudaStream_t s = at::cuda::getCurrentCUDAStream().stream();
    uint8_t* base = work.data_ptr<uint8_t>();
    auto* g_d1 = reinterpret_cast<trex::ExpertDescV2W1*>(base + layout.descs1);
    auto* g_d2 = reinterpret_cast<trex::ExpertDescV2W2*>(base + layout.descs2);
    auto* g_runs = reinterpret_cast<trex::RunV2*>(base + layout.runs);
    auto* x_i8 = reinterpret_cast<int8_t*>(base + layout.x_i8);
    auto* x_sc = reinterpret_cast<float*>(base + layout.x_sc);
    auto* h_i8 = reinterpret_cast<int8_t*>(base + layout.h_i8);
    auto* h_sc = reinterpret_cast<float*>(base + layout.h_sc);

    // Pageable sources are staged before these calls return, so the vectors may go out of scope
    auto upload = [s](void* dst, const void* src, size_t bytes) {
        cudaError_t err = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, s);
        TORCH_CHECK(err == cudaSuccess, "trex_moe_experts: ", cudaGetErrorString(err));
    };
    upload(g_d1, d1.data(), n * sizeof(d1[0]));
    upload(g_d2, d2.data(), n * sizeof(d2[0]));
    upload(g_runs, runs.data(), runs.size() * sizeof(runs[0]));

    const int n_runs = (int)runs.size();
    trex::launch_cptc16_prep_x_rht_q64(
        reinterpret_cast<const __half*>(latent.data_ptr<at::Half>()), g_d1, x_i8, x_sc, (int)n, s);
    trex::launch_cptc16_fused_w1_grouped(g_d1, g_d2, g_runs, n_runs, x_i8, x_sc, h_i8, h_sc, s);
    trex::launch_cptc16_fused_w2_grouped(g_d2, g_runs, n_runs, h_i8, h_sc, y2.data_ptr<float>(), s);
    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "trex_moe_experts: ", cudaGetErrorString(err));
}
