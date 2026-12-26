"""Port the engine's CPTC16 kernels into the fork: namespace trex, fp16 activations."""
import pathlib
import sys
import re

# Usage: python tools/trex/port_kernels.py <engine/src/kernels> [output dir]
# Regenerates codebook/ptx/hadamard/types .cuh and cptc16_*.cu; trex.cuh, trex_ops.cu, platform.cuh and
# tile_acc.cuh are hand-written. The kernels reach the GPU-specific parts only through the last two (NVIDIA / AMD).
FORK = pathlib.Path(__file__).resolve().parents[2]
SRC = pathlib.Path(sys.argv[1])
DST = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else FORK / "exllamav3" / "exllamav3_ext" / "trex"
DST.mkdir(exist_ok = True)


def read(name):
    return (SRC / name).read_text(encoding = "utf-8").replace("\r\n", "\n")


def common(text):
    text = text.replace("namespace nemo", "namespace trex")
    text = text.replace("NEMO_", "TREX_").replace("nemo::", "trex::")
    text = text.replace('#include "kernels/', '#include "')
    return text


def half_io(text):
    """Activations are fp16 in ExLlamaV3"""
    text = text.replace("__nv_bfloat16*", "__half*")
    text = text.replace("__nv_bfloat16", "__half")
    text = text.replace("__float2bfloat16_rn", "__float2half_rn")
    text = text.replace("__bfloat162float", "__half2float")
    return text


def portable(text):
    """Route what differs between NVIDIA and AMD through platform.cuh"""
    text = sub(text, '#include "ptx.cuh"\n', '#include "tile_acc.cuh"\n', 1)
    text = text.replace("__dp4a(", "ptx::sdot4(")
    return text.replace("__funnelshift_r(", "ptx::funnel_r(")


def tile_acc(text, count):
    """The tensor core product of the grouped / prefill bodies, fragment layouts and all, becomes TileAcc"""
    # Accumulators
    text, n1 = re.subn(r"float facc\[NTILES\]\[4\];\n.*?facc\[nt\]\[0\] = facc\[nt\]\[1\] = facc\[nt\]\[2\] = facc\[nt\]\[3\] = 0\.0f;\n",
                       "TileAcc<NTILES> acc;\n    acc.clear();\n", text, flags = re.S)
    text, n2 = re.subn(r"\n    int32_t c\[NTILES\]\[4\];(?=\n)", "", text)

    # The product of one tile pair and the fold at the end of each 64-column block
    step = re.compile(
        r"( +)const uint32_t a0 = .*?"
        r"const int8_t\* \w+ = (?P<b>\w+) \+ \(size_t\)\((?P<off>\w+) \+ tok\) \* (?P<stride>[\w.]+);.*?"
        r"(?P<sc>\w+)\[\(size_t\)\(\w+ \+ tokA\) \* (?P<scstride>\([^)]*\)|\w+) \+ blk\].*?"
        r"facc\[nt\]\[3\] = fmaf\(.*?\n +\}\n +\}\n", re.S)

    def step_repl(m):
        i = m[1]
        n = valid[0]
        stride, scstride = m["stride"], m["scstride"]
        bare = scstride[1:-1] if scstride.startswith("(") else scstride
        return (f"{i}acc.mma(wa, {m['b']} + (size_t){m['off']} * {stride} + pair * 32, {stride}, {n}, (pair & 1) == 0);\n"
                f"{i}if (pair & 1)\n"
                f"{i}    acc.fold({m['sc']} + (size_t){m['off']} * {scstride} + (pair >> 1), {bare}, {n});\n")

    # G in the expert bodies, nt_valid in the prefill kernel
    valid = []
    out, pos, n3 = [], 0, 0
    for m in step.finditer(text):
        valid[:] = [re.search(r"if \(tok < (\w+)\)", m[0])[1]]
        out += [text[pos : m.start()], step_repl(m)]
        pos, n3 = m.end(), n3 + 1
    text = "".join(out) + text[pos:]

    # Results to shared memory
    store = re.compile(
        r"#pragma unroll\n +for \(int nt = 0; nt < NTILES; \+\+nt\) \{\n +const int tokA = nt \* 8 \+ 2 \* tig;\n"
        r" +const int tokB = tokA \+ 1;\n +if \(tokA < (\w+)\) \{.*?facc\[nt\]\[0\] \* (\w+);.*?facc\[nt\]\[3\] \* \w+;\n"
        r" +\}\n +\}\n", re.S)
    text, n4 = store.subn(lambda m: f"acc.store(s_y, warp, {m[1]}, {m[2]});\n", text)
    assert n1 == n2 == n3 == n4 == count, (n1, n2, n3, n4)

    # Lane indices only the fragments needed (the single-job bodies never declare them)
    return text.replace("    const int gid = lane >> 2;\n", "").replace("    const int tig = lane & 3;\n", "")


def write(name, text):
    (DST / name).write_text(text, encoding = "utf-8", newline = "\n")


def lines(text, a, b):
    """1-based inclusive line range"""
    return "\n".join(text.split("\n")[a - 1 : b]) + "\n"


def sub(text, old, new, count = None):
    n = text.count(old)
    assert n and (count is None or n == count), (old, n)
    return text.replace(old, new)


# ---- headers
for name in ("codebook.cuh", "ptx.cuh", "hadamard.cuh"):
    write(name, common(read(name)))

types = read("ncq_ops.cuh")
structs = []
for s in ("Cptc16Weight", "ExpertDescV2W1", "ExpertDescV2W2", "RunV2"):
    m = re.search(rf"^struct {s} \{{.*?^\}};\n", types, flags = re.M | re.S)
    structs.append(m.group(0))
write("types.cuh", "#pragma once\n#include <cuda_fp16.h>\n#include <cstdint>\n\nnamespace trex {\n\n"
      + "\n".join(structs) + "\n} // namespace trex\n")

# ---- dense (non-expert) GEMV / GEMM
d = read("cptc16_dense_ops.cu")
head = lines(d, 1, 345)
multi = head.index("struct MultiCptcSpec4")
gemv_kernels = head[:multi]
rest = d[d.index("// Prefill Tensor Core GEMM") :]
gemm_kernel = rest[: rest.index("template <typename OutT, bool RELU2, bool ADD_ADDEND>\nstatic void dispatch_gemv")]
disp_gemv = rest[rest.index("template <typename OutT, bool RELU2, bool ADD_ADDEND>\nstatic void dispatch_gemv") :
                 rest.index("template <int NMAT>\nstatic void dispatch_multi")]
disp_gemm = rest[rest.index("template <typename OutT, bool RELU2>\nstatic void dispatch_gemm") :
                 rest.index("} // namespace\n")]
d = gemv_kernels + gemm_kernel + disp_gemv + disp_gemm + "} // namespace\n"

# Activations and addends are applied by the caller in ExLlamaV3, so only the plain product is kept
d = re.sub(r"__device__ __forceinline__ float dense_relu2_bf16\(.*?^\}\n\n", "", d, flags = re.M | re.S)
d = re.sub(r"if constexpr \(sizeof\(OutT\) == 2\) \{\n\s*if constexpr \(RELU2\) \{.*?\n(\s*)\} else \{\n\s*y\[r\] = val;\n\s*\}",
           r"if constexpr (sizeof(OutT) == 2) {\n                y[r] = __float2bfloat16_rn(val);\n\1} else {\n\1    y[r] = val;\n\1}",
           d, flags = re.S)
d = sub(d, "                if constexpr (RELU2) val = dense_relu2_bf16(val, clamp_scale);\n", "")
d = sub(d, "bool RELU2, bool ADD_ADDEND, ", "")
d = sub(d, "bool RELU2, bool ADD_ADDEND>", ">")
d = sub(d, "bool RELU2, ", "")
d = sub(d, ", bool RELU2>", ">")
d = sub(d, "RELU2, ADD_ADDEND, ", "")
d = sub(d, "<OutT, RELU2, false>", "<OutT>")
d = sub(d, "<OutT, RELU2, ", "<OutT, ")
d = re.sub(r"(<typename OutT), >", r"\1>", d)
d = re.sub(r", const __nv_bfloat16\* __restrict__ addend, float clamp_scale", "", d)
d = re.sub(r",\s*const __nv_bfloat16\* addend, float clamp_scale", "", d)
d = sub(d, ", y, addend, clamp_scale", ", y")
d = re.sub(r"\bnullptr, clamp_scale, ", "", d)
d = re.sub(r"int T, float clamp_scale\n", "int T\n", d)
d = re.sub(r"\n\s*float clamp_scale, int8_t\* d_xi8", "\n    int8_t* d_xi8", d)
d = sub(d, ", nt, clamp_scale", ", nt")
d = half_io(common(d))
d = d[d.index('#include "') :]
d = sub(d, '#include "ncq_ops.cuh"\n', '#include "types.cuh"\n')
d = tile_acc(portable(d), 1)

d += """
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
"""
write("cptc16_dense.cu",
      "// CPTC16 matrix-vector (decode) and matrix-matrix (prefill) products, RID 9..13, L = 12.\n"
      "// Ported from the T-REX engine's cptc16_dense_ops.cu with fp16 activations.\n\n" + d)

# ---- MoE experts
m = read("cptc16_moe_ops.cu")
start = m.index('#include "kernels/ncq_ops.cuh"')
helpers = m[start : m.index("// 4. w2 [768, 4096] GEMV")]
helpers = helpers[: helpers.rindex("// ====")]
w1_body = m[m.index("// Fused/grouped CPTC16 kernels") : m.index("__global__ void __launch_bounds__(256) cptc16_fused_w1_g1_kernel")]
w1_body = "// ============================================================================\n" + w1_body
s = m.index("__global__ void __launch_bounds__(256) cptc16_fused_w1_grouped_kernel")
w1_kernel = m[s : m.index("\n}\n", s) + 3] + "\n"
w2 = m[m.index("template <int GMAX>\n__device__ __forceinline__ void cptc16_w2_body(") : m.index("__global__ void __launch_bounds__(192) cptc16_prep_x_meta_kernel")]
w2 = re.sub(r"\n// ====[^\n]*\n(//[^\n]*\n)*\s*$", "\n", w2)


def function(text, name):
    s = text.index("void " + name + "(")
    return text[s : text.index("\n}\n", s) + 3]


launch = "".join(function(m, n) + "\n" for n in (
    "launch_cptc16_prep_x_rht_q64", "launch_cptc16_fused_w1_grouped", "launch_cptc16_fused_w2_grouped"))
body = helpers + w1_body + w1_kernel + w2 + launch + "} // namespace trex\n"
# Only the activation I/O changes type here; the squared ReLU keeps its bf16 rounding (model parity)
body = sub(body, "const __nv_bfloat16* __restrict__ lat_in", "const __half* __restrict__ lat_in", 1)
body = sub(body, "const __nv_bfloat16* x = lat_in", "const __half* x = lat_in", 1)
body = sub(body, "v[k] = __bfloat162float(x[idx])", "v[k] = __half2float(x[idx])", 1)
body = sub(body, "const __nv_bfloat16* lat_in,", "const __half* lat_in,", 1)
body = common(body).replace('#include "ncq_ops.cuh"\n', '#include "types.cuh"\n')
body = tile_acc(portable(body), 2)
write("cptc16_moe.cu",
      "// CPTC16 MoE experts, RID 0..8, L = 12 or 14: y2 = W2 @ relu2(W1 @ x) per (token, expert) job.\n"
      "// Ported from the T-REX engine's cptc16_moe_ops.cu with fp16 latent input.\n\n" + body)
for f in sorted(DST.iterdir()):
    print(f.name, len(f.read_text(encoding = "utf-8").split("\n")))
