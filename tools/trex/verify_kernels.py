"""
T-REX kernels in this fork vs. a reference decode followed by an fp32 matmul.

Usage: python tools/trex/verify_kernels.py <model.trex> <quantization project dir>
The project dir provides quant/cptc16_quant_core.py, quant/cptc16_prod.dll and proto/.
"""
import sys, collections, pathlib
import torch
FORK = pathlib.Path(__file__).resolve().parents[2]
P, PROJECT = sys.argv[1], pathlib.Path(sys.argv[2])
sys.path.insert(0, str(FORK))
sys.path.insert(0, str(PROJECT / "quant"))
sys.path.insert(0, str(PROJECT / "proto"))
from cptc16_quant_core import CPTC16, PROD_DLL, decode_and_unrotate_v2
from exllamav3.loader.trex import TrexCollection, TrexFile
from exllamav3.ext import exllamav3_ext as ext

dev = torch.device("cuda")
stc = TrexCollection(P)
codec = CPTC16(PROD_DLL)
torch.manual_seed(0)

def ref_weight(tiles, su, sv, rows, cols, rid, lbits):
    nw = tiles.numel() // 4 // (rows // 16) // (cols // 16)
    pk = tiles.contiguous().view(torch.uint32).view(rows // 16, cols // 16, nw)
    return decode_and_unrotate_v2(codec, pk, su, sv, rid, lbits)

def rel(a, b):
    return ((a - b).norm() / b.norm()).item()

# Dense: every CPTC16 matrix, at one row (GEMV), a few rows and more than one chunk (GEMM)
keys = [k for k in stc.records if stc.is_cptc16(k)]
worst = collections.defaultdict(float)
for k in keys:
    w = stc.get_cptc16(k, dev)
    W = ref_weight(w["tiles"], w["su"], w["sv"], w["rows"], w["cols"], w["rate_id"], w["l_bits"])
    for T in (1, 5, 70):
        x = torch.randn(T, w["cols"], device=dev).half()
        y = torch.empty(T, w["rows"], device=dev, dtype=torch.float)
        wi = torch.empty(min(T, 64) * w["cols"], dtype=torch.int8, device=dev)
        ws = torch.empty(min(T, 64) * w["cols"] // 64, dtype=torch.float, device=dev)
        ext.trex_linear(x, w["tiles"], w["su"], w["sv"], w["rate_id"], w["l_bits"], y, wi, ws)
        e = max(rel(y[i], x[i].float() @ W.T) for i in range(T))
        tag = (w["rate_id"], "gemv" if T == 1 else "gemm")
        worst[tag] = max(worst[tag], e)
    del W
print(f"dense: {len(keys)} matrices; worst per-row relative error by (rate, path):")
for t, v in sorted(worst.items()):
    print("  ", t, f"{v:.4f}")

# MoE: one expert of every (w1 rate, w2 rate, L) combination over all layers
combos = {}
for key, (entry, header) in stc.moe.items():
    for e in header["experts"]:
        combos.setdefault((e["w1_rid"], e["w2_rid"], e["l_bits"]), (entry, e))
mm = TrexFile.open(P).mmap()
errs = {}
parts = ("w1_tiles", "w1_su", "w1_sv", "w2_tiles", "w2_su", "w2_sv")
for combo, (entry, e) in sorted(combos.items()):
    start = entry["offset"] + e["slab_off"]
    slab = mm[start:start + e["slab_bytes"]].clone().to(dev)
    def part(n, half=False):
        off, ln = e[n]
        t = slab[off:off + ln].clone()
        return t.view(torch.half) if half else t
    W1 = ref_weight(part("w1_tiles"), part("w1_su", True), part("w1_sv", True), 4096, 768, e["w1_rid"], e["l_bits"])
    W2 = ref_weight(part("w2_tiles"), part("w2_su", True), part("w2_sv", True), 768, 4096, e["w2_rid"], e["l_bits"])
    table = torch.tensor([[e[p][0] for p in parts] + [e["w1_rid"], e["w2_rid"], e["l_bits"]]], dtype=torch.int64)
    T = 40
    latent = (torch.randn(T, 768, device=dev) * 2).half()
    toks = torch.arange(T, dtype=torch.int32)
    y2 = torch.empty(T, 768, device=dev, dtype=torch.float)
    work = torch.empty(ext.trex_moe_workspace_size(T), dtype=torch.uint8, device=dev)
    ext.trex_moe_experts(latent, toks, torch.zeros(T, dtype=torch.int32), table, slab, y2, work)
    h = latent.float() @ W1.T
    h = (16 * torch.tanh(h / 16)).relu().square()
    ref = h @ W2.T
    errs[combo] = max(rel(y2[i], ref[i]) for i in range(T))
print(f"moe: {len(errs)} rate combinations; worst per-row relative error:")
for c, v in sorted(errs.items()):
    print("  ", c, f"{v:.4f}")
