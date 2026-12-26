"""
Check the AMD code paths of the T-REX kernels.

Without an AMD GPU (on NVIDIA): builds the kernels three more times with TREX_EMULATE_AMD = 10, 11, 12 (RDNA2,
RDNA3, RDNA4: same sources as a ROCm build takes, with the AMD instructions written out in CUDA) and compares
every output bit for bit with the installed build. The arithmetic is integer up to the block scales, so anything
but equality is a bug. This covers the lane / fragment indexing and the portable replacements for the PTX
instructions, not whether hipify and hipcc accept the sources or how the AMD instructions themselves behave.

On an AMD GPU: compares the installed build with outputs saved by the NVIDIA one (no compiler needed here).

Usage:
    python tools/trex/verify_amd.py <model.trex>                      emulated AMD paths, on NVIDIA
    python tools/trex/verify_amd.py <model.trex> --save ref.pt        on NVIDIA: write reference outputs (~120 MB)
    python tools/trex/verify_amd.py <model.trex> --compare ref.pt     on AMD: check against them
The first form needs what building the extension needs (on Windows, an x64 Native Tools command prompt).
"""
import argparse, importlib.util, os, pathlib, shutil, subprocess, sys, tempfile

FORK = pathlib.Path(__file__).resolve().parents[2]
TREX = FORK / "exllamav3" / "exllamav3_ext" / "trex"
MODES = {10: "RDNA2", 11: "RDNA3", 12: "RDNA4"}

BINDINGS = """#include <torch/extension.h>
#include "trex/trex.cuh"
PYBIND11_MODULE({name}, m) {{
    m.def("trex_linear", &trex_linear);
    m.def("trex_moe_workspace_size", &trex_moe_workspace_size);
    m.def("trex_moe_experts", &trex_moe_experts);
}}
"""


def build(mode, work):
    from setuptools import setup
    from torch.utils.cpp_extension import BuildExtension, CUDAExtension, CUDA_HOME

    # The flags of the installed build (--use_fast_math among them), or the float steps round differently
    spec = importlib.util.spec_from_file_location("cuda_flags", FORK / "exllamav3" / "util" / "cuda_flags.py")
    cuda_flags = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cuda_flags)

    name = f"trex_amd{mode}"
    shutil.rmtree(work, ignore_errors = True)
    shutil.copytree(TREX, work / "trex")
    (work / "bindings.cpp").write_text(BINDINGS.format(name = name))
    os.chdir(work)
    nvcc = cuda_flags.cuda_cflags(cuda_home = CUDA_HOME) + [f"-DTREX_EMULATE_AMD={mode}"]
    if os.name == "nt":
        nvcc += ["-DWIN32_LEAN_AND_MEAN", "-DNOMINMAX", "-Xcompiler=/Zc:preprocessor"]
    setup(
        name = name,
        script_args = ["build_ext", "--build-lib", "lib", "--build-temp", "tmp"],
        ext_modules = [CUDAExtension(
            name,
            sources = ["bindings.cpp", "trex/trex_ops.cu", "trex/cptc16_dense.cu", "trex/cptc16_moe.cu"],
            include_dirs = [str(work)],
            extra_compile_args = {"cxx": [], "nvcc": nvcc},
        )],
        cmdclass = {"build_ext": BuildExtension},
    )


def load(mode, work):
    name = f"trex_amd{mode}"
    path = next((work / "lib").glob(name + "*"))
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def cases(model, full):
    """
    Yields (kind, label, input, run): run(module, input) returns the output of the module's kernel.
    full: every dense matrix, dtype and grouping. Otherwise one matrix of each shape and rate and fewer lengths
    """
    import torch
    sys.path.insert(0, str(FORK))
    from exllamav3.loader.trex import TrexCollection, TrexFile

    dev = torch.device("cuda")
    stc = TrexCollection(model)

    def rand(seed, *shape):
        return torch.randn(*shape, generator = torch.Generator().manual_seed(seed))

    # Dense: one row (GEMV), a partial and more than one full 64-token tile (tile product)
    keys = [k for k in stc.records if stc.is_cptc16(k)]
    seen = set()
    for n, key in enumerate(keys):
        w = stc.get_cptc16(key, dev)
        shape = (w["rows"], w["cols"], w["rate_id"], w["l_bits"])
        if not full and shape in seen:
            continue
        seen.add(shape)
        for T in ((1, 5, 17, 70) if full else (1, 5, 70)):
            x = rand(n * 100 + T, T, w["cols"]).half()
            for dtype in ((torch.float, torch.half) if full else (torch.float,)):
                def run(m, x, w = w, T = T, dtype = dtype):
                    y = torch.empty(T, w["rows"], device = dev, dtype = dtype)
                    wi = torch.zeros(min(T, 64) * w["cols"], dtype = torch.int8, device = dev)
                    ws = torch.zeros(min(T, 64) * w["cols"] // 64, dtype = torch.float, device = dev)
                    m.trex_linear(x.to(dev), w["tiles"], w["su"], w["sv"], w["rate_id"], w["l_bits"], y, wi, ws)
                    return y
                yield "dense", f"{key} T={T} {dtype}", x, run

    # Experts: one of every rate combination, at token counts that reach every grouped body (1, 2 .. 32 per run)
    combos = {}
    for _, (entry, header) in stc.moe.items():
        for e in header["experts"]:
            combos.setdefault((e["w1_rid"], e["w2_rid"], e["l_bits"]), (entry, e))
    mm = TrexFile.open(model).mmap()
    parts = ("w1_tiles", "w1_su", "w1_sv", "w2_tiles", "w2_su", "w2_sv")
    for n, (combo, (entry, e)) in enumerate(sorted(combos.items())):
        start = entry["offset"] + e["slab_off"]
        slab = mm[start:start + e["slab_bytes"]].clone().to(dev)
        table = torch.tensor([[e[p][0] for p in parts] + [e["w1_rid"], e["w2_rid"], e["l_bits"]]], dtype = torch.int64)
        for T in ((1, 2, 3, 4, 7, 8, 13, 16, 29, 32, 40) if full else (1, 4, 40)):
            x = (rand(n * 100 + T, T, 768) * 2).half()
            def run(m, x, T = T, slab = slab, table = table):
                y2 = torch.empty(T, 768, device = dev, dtype = torch.float)
                work = torch.zeros(m.trex_moe_workspace_size(T), dtype = torch.uint8, device = dev)
                jobs = torch.arange(T, dtype = torch.int32)
                m.trex_moe_experts(x.to(dev), jobs, torch.zeros(T, dtype = torch.int32), table, slab, y2, work)
                return y2
            yield "expert", f"rates {combo} T={T}", x, run


def compare_emulated(model, modules):
    import collections
    import torch
    sys.path.insert(0, str(FORK))
    from exllamav3.ext import exllamav3_ext as ext

    count = collections.Counter()
    bad = collections.defaultdict(list)
    for kind, label, x, run in cases(model, full = True):
        ref = run(ext, x)
        count[kind] += 1
        for mode, module in modules.items():
            if not torch.equal(run(module, x).view(torch.uint8), ref.view(torch.uint8)):
                bad[mode].append(label)

    print(f"cases: {count['dense']} dense, {count['expert']} expert")
    for mode in modules:
        print(f"{MODES[mode]} paths: {len(bad[mode])} differ from the installed build")
        for label in bad[mode][:5]:
            print("     ", label)
    return not any(bad.values())


def save_reference(model, path):
    import torch
    sys.path.insert(0, str(FORK))
    from exllamav3.ext import exllamav3_ext as ext

    ref = {label: (x.clone(), run(ext, x).cpu()) for _, label, x, run in cases(model, full = False)}
    torch.save(ref, path)
    print(f"{len(ref)} cases written to {path}")


def compare_reference(model, path, tolerance = 1e-4):
    import torch
    sys.path.insert(0, str(FORK))
    from exllamav3.ext import exllamav3_ext as ext

    ref = torch.load(path, weights_only = True)
    worst, bad, count = {"dense": 0.0, "expert": 0.0}, [], 0
    for kind, label, _, run in cases(model, full = False):
        x, want = ref[label]    # the saved input, so that both machines see the same one
        got = run(ext, x).cpu()
        error = ((got.float() - want.float()).norm() / want.float().norm()).item()
        worst[kind] = max(worst[kind], error)
        count += 1
        if not error <= tolerance:    # also catches nan
            bad.append((label, error))

    print(f"{count} cases, largest relative error: {worst['dense']:.2e} dense, {worst['expert']:.2e} expert")
    print(f"{len(bad)} above {tolerance:g}")
    for label, error in bad[:10]:
        print(f"      {label}: {error:.3e}")
    return not bad


def main():
    p = argparse.ArgumentParser(description = __doc__.split("\n")[1])
    p.add_argument("model", nargs = "?")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--save", help = "write reference outputs of the installed build")
    group.add_argument("--compare", help = "compare the installed build with saved reference outputs")
    p.add_argument("--work", default = str(pathlib.Path(tempfile.gettempdir()) / "trex_verify_amd"))
    p.add_argument("--build", type = int, help = argparse.SUPPRESS)
    args = p.parse_args()
    work = pathlib.Path(args.work).resolve()
    if args.build:
        build(args.build, work / str(args.build))
        return
    if not args.model:
        p.error("the .trex file is required")
    if args.save:
        save_reference(args.model, args.save)
        return
    if args.compare:
        sys.exit(0 if compare_reference(args.model, args.compare) else 1)

    # Each variant is built in its own process (setup() and chdir leave state behind)
    for mode in MODES:
        print(f"building the {MODES[mode]} paths ...", flush = True)
        work.mkdir(parents = True, exist_ok = True)
        log = work / f"build_{mode}.log"
        with open(log, "w") as f:
            status = subprocess.run(
                [sys.executable, __file__, "--build", str(mode), "--work", str(work)],
                stdout = f, stderr = subprocess.STDOUT).returncode
        if status:
            sys.exit(f"build failed, see {log}")

    import torch  # before the built modules, which link against its libraries
    modules = {mode: load(mode, work / str(mode)) for mode in MODES}
    sys.exit(0 if compare_emulated(args.model, modules) else 1)


if __name__ == "__main__":
    main()
