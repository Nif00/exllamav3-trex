# ExLlamaV3 with T-REX support

A fork of ExLlamaV3 v1.7.6 (branch `trex`) that loads `NemoChonk-Nano-95B-A7B-Preview` directly from its
single `.trex` file. No `config.json`, `tokenizer.json` or conversion step is needed.

## Build

The extension has new GPU kernels, so it has to be built. On NVIDIA you need PyTorch with CUDA, the CUDA
toolkit and a C++ compiler. For AMD see [AMD (ROCm)](#amd-rocm).

Windows (MSVC 2022 build tools):

```bat
build_trex.bat C:\path\to\python.exe
```

The script builds for `sm_86`; set `TORCH_CUDA_ARCH_LIST` first for another GPU. On Linux the equivalent is
`python setup.py build_ext --inplace` (untested).

## Run

`-m` takes the `.trex` file, or a directory that holds exactly one and no `config.json`.

```
python tools/trex/chat.py -m path/to/model.trex
```

For image input, pass `--image`, or type `/image path/to/photo.png your question` during a chat (quote a
path that has spaces). The vision tower is loaded only while an image is encoded, and the expert cache
gives up its VRAM for that long.

```
python tools/trex/chat.py -m path/to/model.trex --image photo.png --prompt "Describe this image."
```

`tools/trex/chat.py` needs no packages beyond the library's own. The stock `examples/chat.py` should work
with `-mode mistral3` after `pip install -r requirements_examples.txt`; only its model loading and prompt
format were exercised here, not its console interface.

From Python it's the usual API:

```python
from exllamav3 import Config, Model, Cache, Tokenizer

config = Config.from_directory("path/to/model.trex")
model = Model.from_config(config)
cache = Cache(model, max_num_tokens = 8192)
model.load()
tokenizer = Tokenizer.from_config(config)
```

## What was added

| File | What it does |
|---|---|
| `exllamav3/loader/trex.py` | Reads the `.trex` container, builds the model config (including the vision tower's) and the tokenizer (from the embedded Tekken file), and stands in for `SafetensorsCollection`. Decodes DF11 and INT8 tensors to fp16. |
| `exllamav3/exllamav3_ext/trex/` | CPTC16 kernels ported from the T-REX engine: dense GEMV/GEMM and grouped MoE experts. `platform.cuh` and `tile_acc.cuh` hold what differs between NVIDIA and AMD. |
| `exllamav3/modules/quant/trex.py` | `LinearTREX`: a linear layer whose weight stays compressed in VRAM. |
| `exllamav3/modules/trex_moe.py` | `TrexSparseMLP`: routes each token, and runs the chosen experts. |
| `exllamav3/modules/trex_experts.py` | Reads expert slabs from the file and keeps recently used ones in spare VRAM. |

Small edits: `model/config.py`, `architecture/nemochonk.py`, `tokenizer/tokenizer.py`, `modules/linear.py`,
`exllamav3_ext/bindings.cpp`. `exllamav3_ext/moe_unswizzle.cu` has an unrelated fix: upstream v1.7.6 didn't
compile with CUDA 12.9 and MSVC 14.44.

The GDP and DSA attention layers run on ExLlamaV3's ordinary (non-fused) paths.

## Measured

RTX 3060 Ti (8 GiB), 64 GB RAM, NVMe, Windows 11, Python 3.11, torch 2.10.0+cu128, CUDA 12.9.

| | |
|---|---|
| VRAM | 3.4 GiB after loading; up to 5.7 GiB once the expert cache fills |
| Generation, one request | about 7.4 tokens/s (5.7 before the expert cache) |
| Generation, four requests | about 14 tokens/s combined (11 before) |
| Prefill, 3,146-token prompt | about 8 s |

These are with the `.trex` file already in the OS page cache. Right after a reboot it comes off the disk as it
is used, and everything is much slower until then: the same prompt once took 48 s. Repeat runs vary: one
request has measured between 5.9 and 7.4 tokens/s with unchanged kernel timings.

Correctness:

- `tools/trex/verify_kernels.py` compares the kernels with a reference decode. All 313 dense matrices are
  within 1.0% relative error; the 46 expert rate combinations are within 4.3%, most about 1%. Kernel inputs
  are quantized to int8, so some error is expected.
- The tokenizer gave the same ids as `mistral_common` on 13 test strings.
- On four prompts from the quantization project's evaluation, the top token and its probability (" Paris"
  75%, " cos" 86%, " Au" and " **" tied at 35%, " fib" 99.9%) are within 2.5 points of the recorded values.

## Limits

- Image input has only been checked by hand, with a drawn test image. The vision tower's outputs haven't been
  compared with the original model's here.
- The MTP speculative head is not included.
- One GPU. No tensor-parallel or multi-GPU split, no LoRA on the experts, no re-quantizing.
- AMD support has never been compiled by `hipcc` or run on an AMD GPU (see below).
- The expert kernels expect this model's shapes (latent 768, expert hidden 4096, tanh clamp 16) and the
  dense kernels rate ids 9 to 13. A different `.trex` layout may need changes.
- Experts stay in system memory, so keep enough RAM free to cache the 33.8 GB file.

## AMD (ROCm)

**Untested on AMD: these kernels have not been compiled by `hipcc` or run on an AMD GPU.** Treat a build or
output failure as expected until someone has tried it.

Support follows upstream ExLlamaV3: Linux, RDNA (`gfx10`) or newer, no Instinct cards. Build as in "Option 5"
of the [README](README.md), running `pip install --no-build-isolation .` from this directory, not installing
an upstream wheel. Then check the kernels before trusting any output, against reference outputs from an NVIDIA
build (`verify_kernels.py` can't run there, its reference decoder is a Windows DLL):

```sh
python tools/trex/verify_amd.py path/to/model.trex --save ref.pt       # on the NVIDIA machine
python tools/trex/verify_amd.py path/to/model.trex --compare ref.pt    # on the AMD machine
```

It passes when every case is within a relative error of 1e-4; only the last float steps should differ. If a
`.hip` compile fails, the likely places are `trex/platform.cuh` and `trex/tile_acc.cuh`.

| Cards | Tile products | Single tokens |
|---|---|---|
| RDNA4 (RX 9000) | `v_wmma_i32_16x16x16_iu8`, gfx12 layout | `v_dot4` |
| RDNA3 (RX 7000) | `v_wmma_i32_16x16x16_iu8` | `v_dot4` |
| RDNA2 (RX 6000) | `v_dot4` | `v_dot4` |
| RDNA1 (RX 5000) | `v_dot4` where the chip has it, else scalar (slow) | the same |

The NVIDIA-only asynchronous copies into shared memory become ordinary copies. Speed on AMD is unknown; the
kernels keep the block shapes tuned for NVIDIA.

What was checked, all on the NVIDIA card:

- `tools/trex/verify_amd.py` builds the RDNA2, RDNA3 and RDNA4 code paths with CUDA, writing the AMD
  instructions out in CUDA. All three matched the NVIDIA build bit for bit on 3,010 cases (all 313 dense
  matrices and 46 expert rate combinations). It caught deliberately planted errors in both kinds of tile
  product. It checks indexing and arithmetic, not the real instructions or the compiler.
- torch's CUDA-to-HIP translator processes the sources without errors.
- The NVIDIA build gives bit-identical results to the one before the port, at the same kernel speed.

## Speed

Decoding one token uses 280 experts (10 in each of 28 layers), about 555 MB. They don't all fit in VRAM, so
all layers share a cache of recently used ones: a ring buffer that overwrites the oldest first. It takes the
VRAM that is free at the first decode step, less 1.5 GiB for later allocations. On the 8 GiB card that was
1.9 GiB, and about half of the expert requests hit it.

`EXL3_TREX_EXPERT_CACHE` sets the cache size in GiB, and `0` turns it off. Lower it if another program needs
VRAM while the model is running; raise it if you have VRAM to spare beyond the default. Prefill of more than
64 tokens reads from the cache but doesn't add to it.

Greedy output can differ from one run to the next, with or without the cache. With
`torch.use_deterministic_algorithms(True)` (and `CUBLAS_WORKSPACE_CONFIG=:4096:8`) it repeats, and the text
is identical with the cache on and off.

The next largest costs per token are the decode kernel for the dense matrices and the GDP attention layers.

## Kernel port

`tools/trex/port_kernels.py <engine/src/kernels>` regenerates the ported kernel files from the engine's
sources. `trex.cuh`, `trex_ops.cu`, `platform.cuh` and `tile_acc.cuh` in the same directory are written by
hand.
