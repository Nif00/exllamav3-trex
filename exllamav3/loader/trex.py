"""
T-REX (.trex) single-file checkpoint support.

A .trex file is: 8-byte magic, uint32 version, uint32 flags, uint64 header length, JSON header,
then 4096-aligned sections (embedded Tekken tokenizer, non-expert tensors, one slab per MoE layer).

TrexCollection stands in for SafetensorsCollection: it answers to the Hugging Face tensor names the
NemoChonk modules ask for, and decodes the small DF11 / INT8 / raw tensors to fp16 on fetch. CPTC16
weights are handed out in compressed form (get_cptc16), and MoE experts stay on disk / in host RAM
(moe_layer), to be decoded by the kernels in exllamav3_ext/trex.
"""

from __future__ import annotations
import base64
import glob
import json
import os
import struct
import time
from contextlib import contextmanager
import numpy as np
import torch
from .safetensors import STCMetrics

TREX_MAGIC = b"TREX\0\0\0\0"
ARCH = "NemoChonkForConditionalGeneration"
LM = "model.language_model"


def find_trex_file(path: str) -> str | None:
    """
    The .trex file a model path refers to: the path itself, or the only .trex file of a directory
    that has no config.json. None for anything else (ordinary model directories).
    """
    if os.path.isfile(path):
        return path if path.lower().endswith(".trex") else None
    if os.path.isfile(os.path.join(path, "config.json")):
        return None
    files = glob.glob(os.path.join(glob.escape(path), "*.trex"))
    if len(files) > 1:
        raise ValueError(f"Several .trex files in {path}, pass the path of one of them")
    return files[0] if files else None


def read_config_dict(directory: str) -> dict:
    """config.json of a model directory, or the equivalent built from its .trex file"""
    trex_path = find_trex_file(directory)
    if trex_path:
        return TrexFile.open(trex_path).config_dict()
    with open(os.path.join(directory, "config.json"), encoding = "utf8") as f:
        return json.load(f)


class TrexFile:

    _cache: dict = {}

    def __init__(self, path: str):
        self.path = path
        with open(path, "rb") as f:
            prefix = f.read(24)
            if len(prefix) != 24 or prefix[:8] != TREX_MAGIC:
                raise ValueError(f"{path} is not a T-REX file")
            version = struct.unpack_from("<I", prefix, 8)[0]
            if version != 1:
                raise ValueError(f"{path}: unsupported T-REX version {version}")
            header_len = struct.unpack_from("<Q", prefix, 16)[0]
            self.header = json.loads(f.read(header_len))
        self.file_size = os.path.getsize(path)
        self.params = self.header["params"]
        self.index = self.header["non_experts_index"]
        self.base = self.header["non_experts"]["offset"]
        self.vision = self.header.get("vision")
        self.vision_base = self.vision["offset"] if self.vision else 0
        self.vision_index = self.vision["index"] if self.vision else {}
        self._mmap = None

    @staticmethod
    def open(path: str) -> TrexFile:
        key = (os.path.abspath(path), os.path.getmtime(path))
        if key not in TrexFile._cache:
            TrexFile._cache[key] = TrexFile(path)
        return TrexFile._cache[key]

    def mmap(self) -> torch.Tensor:
        """The whole file as a uint8 tensor over a private (copy-on-write) mapping"""
        if self._mmap is None:
            self._mmap = torch.from_numpy(np.memmap(self.path, dtype = np.uint8, mode = "c"))
        return self._mmap

    def read(self, offset: int, length: int) -> torch.Tensor:
        """Bytes [offset, offset + length) of the file as a fresh uint8 tensor"""
        if offset < 0 or length < 0 or offset + length > self.file_size:
            raise ValueError(f"{self.path}: section [{offset}, +{length}) lies outside the file")
        buf = np.empty(length, dtype = np.uint8)
        with open(self.path, "rb") as f:
            f.seek(offset)
            if f.readinto(memoryview(buf)) != length:
                raise ValueError(f"{self.path}: short read at {offset}")
        return torch.from_numpy(buf)

    def part(self, loc: list, base: int | None = None) -> torch.Tensor:
        """A [offset, length] part of a container section (default: non_experts)"""
        return self.read((self.base if base is None else base) + loc[0], loc[1])

    # ------------------------------------------------------------------ model config / tokenizer

    def config_dict(self) -> dict:
        """The HF config.json this checkpoint corresponds to"""
        p = self.params
        moe, gdp, dsa = p["moe"], p["gdp"], p["dsa"]
        wide = p["residual"]["wide_residual"]
        assert moe["renorm_strategy"] == "NORMALIZED_SIGMOID", moe["renorm_strategy"]
        assert moe.get("num_expert_groups", 1) == 1, "grouped expert routing is not supported"
        text = {
            "model_type": "nemochonk_text",
            "hidden_size": p["dim"],
            "intermediate_size": p["hidden_dim"],
            "num_attention_heads": p["n_heads"],
            "num_key_value_heads": p["n_kv_heads"],
            "head_dim": p["head_dim"],
            "rms_norm_eps": p["norm_eps"],
            "vocab_size": p["vocab_size"],
            "tie_word_embeddings": p["tied_embeddings"],
            "max_position_embeddings": p["max_position_embeddings"],
            "hybrid_layer_pattern": p["hybrid_layer_pattern"],
            "ffn_type": p["ffn_type"],
            "squared_relu_tanh_clamp_scale": p["squared_relu_tanh_clamp_scale"],
            "wide_residual_num_streams": wide["num_residuals"],
            "wide_residual_max_forget": wide["retention"]["max_forget"],
            "gdp_n_qk_heads": gdp["n_qk_heads"],
            "gdp_n_v_heads": gdp["n_v_heads"],
            "gdp_qk_head_dim": gdp["qk_head_dim"],
            "gdp_v_head_dim": gdp["v_head_dim"],
            "gdp_conv_kernel_size": gdp["conv_kernel_size"],
            "gdp_num_householder": gdp["num_householder"],
            "gdp_decay_lower_bound": gdp["decay"]["lower_bound"],
            "dsa_topk": dsa["topk"],
            "dsa_n_heads": dsa["n_heads"],
            "dsa_head_dim": dsa["head_dim"],
            "dsa_norm_eps": dsa["norm_eps"],
            "moe_num_experts": moe["num_experts"],
            "moe_num_experts_per_tok": moe["num_experts_per_tok"],
            "moe_routed_scale": moe["routed_scale"],
            "moe_expert_hidden_dim": moe["expert_hidden_dim"],
            "moe_num_shared_experts": moe["num_shared_experts"],
            "moe_expert_latent_dim": moe["expert_latent_dim"],
            "moe_expert_latent_rms_norm": moe["expert_latent_rms_norm"],
            "moe_router_bias_space": moe["router_bias_space"],
            "moe_shortcut_pos1": moe["shortcut_moe_pos1"],
            "mtp_num_hidden_layers": 0,
        }
        cfg = {
            "architectures": [ARCH],
            "model_type": "nemochonk",
            "bos_token_id": 1,
            "eos_token_id": 2,
            "pad_token_id": 11,
            "vocab_size": p["vocab_size"],
            "text_config": text,
        }
        if self.vision and "vision_encoder" in p:
            ve = p["vision_encoder"]
            cfg["vision_config"] = {
                "model_type": "pixtral",
                "hidden_size": ve["hidden_size"],
                "intermediate_size": ve["intermediate_size"],
                "num_hidden_layers": ve["num_hidden_layers"],
                "num_attention_heads": ve["num_attention_heads"],
                "head_dim": ve["hidden_size"] // ve["num_attention_heads"],
                "num_channels": ve["num_channels"],
                "image_size": ve["image_size"],
                "patch_size": ve["patch_size"],
                "rope_theta": ve["rope_theta"],
                "rms_norm_eps": p["norm_eps"],
            }
            cfg["spatial_merge_size"] = ve["spatial_merge_size"]
            cfg["image_token_id"] = ve["image_token_id"]
            cfg["image_break_token_id"] = ve["image_break_token_id"]
            cfg["image_end_token_id"] = ve["image_end_token_id"]
        return cfg

    def tokenizer_json(self) -> str:
        """The embedded Tekken tokenizer, rewritten as a Hugging Face tokenizers BPE"""
        loc = self.header["tekken"]
        tekken = json.loads(self.read(loc["offset"], loc["length"]).numpy().tobytes())
        specials = tekken.get("special_tokens") or tekken["config"]["special_tokens"]
        num_special = tekken["config"]["default_num_special_tokens"]
        vocab_size = tekken["config"]["default_vocab_size"]

        ranks = {base64.b64decode(v["token_bytes"]): v["rank"] for v in tekken["vocab"]}
        ranks = {tok: r for tok, r in ranks.items() if r < vocab_size - num_special}

        # byte -> printable character, as the ByteLevel pre-tokenizer maps them
        visible = [*range(33, 127), *range(161, 173), *range(174, 256)]
        chars = {b: chr(b) for b in visible}
        n = 0
        for b in range(256):
            if b not in chars:
                chars[b] = chr(256 + n)
                n += 1

        def to_str(tok: bytes) -> str:
            return "".join(chars[b] for b in tok)

        def split_pair(tok: bytes, rank: int):
            # The two pieces whose merge produces tok: run the byte-pair merge with lower ranks only
            parts = [tok[i : i + 1] for i in range(len(tok))]
            while len(parts) > 2:
                best, best_rank = None, rank
                for i in range(len(parts) - 1):
                    r = ranks.get(parts[i] + parts[i + 1])
                    if r is not None and r < best_rank:
                        best, best_rank = i, r
                if best is None:
                    return None
                parts[best : best + 2] = [parts[best] + parts[best + 1]]
            return parts if parts[0] in ranks and parts[1] in ranks else None

        vocab = {s["token_str"]: s["rank"] for s in specials}
        merges = []
        for tok, rank in sorted(ranks.items(), key = lambda kv: kv[1]):
            vocab[to_str(tok)] = num_special + rank
            if len(tok) > 1:
                pair = split_pair(tok, rank)
                if pair is not None:
                    merges.append([to_str(pair[0]), to_str(pair[1])])

        added = [
            {
                "id": s["rank"], "content": s["token_str"], "special": True, "single_word": False,
                "lstrip": False, "rstrip": False, "normalized": False,
            }
            for s in specials
        ]
        byte_level = {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False}
        return json.dumps({
            "version": "1.0",
            "truncation": None,
            "padding": None,
            "added_tokens": added,
            "normalizer": None,
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    {
                        "type": "Split", "pattern": {"Regex": tekken["config"]["pattern"]},
                        "behavior": "Isolated", "invert": False,
                    },
                    byte_level,
                ],
            },
            "post_processor": None,
            "decoder": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False},
            "model": {
                "type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": None,
                "end_of_word_suffix": None, "fuse_unk": False, "byte_fallback": False,
                "ignore_merges": False, "vocab": vocab, "merges": merges,
            },
        }, ensure_ascii = False)


# ---------------------------------------------------------------------- DF11 / INT8 decode

def df11_decode(plane_a: torch.Tensor, plane_e: torch.Tensor, emax: torch.Tensor) -> torch.Tensor:
    """
    DF11 (block exponent) rows to bf16.

    plane_a: uint8 [N, K]      sign + 7 mantissa bits
    plane_e: int32 [N, G, 4, 3] 3-bit exponent offsets, 128 per group of 3 x 32-bit words x 4
    emax:    uint8 [N, G]      group exponent maximum
    """
    N, K = plane_a.shape
    G = K // 128
    words = plane_e.view(N, G, 4, 3)
    w0, w1, w2 = words[..., 0], words[..., 1], words[..., 2]
    # Shifts are on signed int32, so every extraction masks to the bits it needs
    e = [(w0 >> (3 * j)) & 7 for j in range(10)]
    e.append(((w0 >> 30) & 3) | ((w1 & 1) << 2))
    e += [(w1 >> (1 + 3 * j)) & 7 for j in range(10)]
    e.append(((w1 >> 31) & 1) | ((w2 & 3) << 1))
    e += [(w2 >> (2 + 3 * j)) & 7 for j in range(10)]
    e3 = torch.stack(e, dim = -1).view(N, G, 128)
    exp = torch.where(e3 != 0, emax.to(torch.int32).unsqueeze(-1) - 7 + e3, 0).view(N, K)
    a = plane_a.to(torch.int32)
    bits = ((a & 0x80) << 8) | (exp << 7) | (a & 0x7F)
    bits = torch.where(bits >= 0x8000, bits - 0x10000, bits)
    return bits.to(torch.int16).view(torch.bfloat16)


class TrexCollection:
    """SafetensorsCollection stand-in over one .trex file"""

    is_trex = True

    def __init__(self, path: str):
        self.file = TrexFile.open(path)
        self.directory = os.path.dirname(os.path.abspath(path))
        self.deferred_mode = False
        self.new_tensors = None
        self.metrics = STCMetrics()
        self.expert_store = None    # VRAM residency of MoE experts, set up by TrexSparseMLP
        self.tensor_file_map = {}
        self.file_headers = {}
        self.records = {}      # HF tensor key -> index record
        self.record_base = {}  # HF tensor key -> section byte offset in .trex file
        self.moe = {}          # HF module key ({block}.ffn) -> (moe_layers entry, header)
        self._map_keys()
        self.tensor_file_map = {k: path for k in self.records}

    def _map_keys(self):
        from ..architecture.nemochonk import parse_hybrid_layer_pattern
        specs = parse_hybrid_layer_pattern(self.file.params["hybrid_layer_pattern"])
        owner = {}
        for spec in specs:
            owner[spec["mixer_sublayer_idx"]] = spec["block_idx"]
            if spec["ffn_sublayer_idx"] is not None:
                owner[spec["ffn_sublayer_idx"]] = spec["block_idx"]

        mixer = {
            "wq": "q_proj", "wk": "k_proj", "wv": "v_proj", "wo_gate": "o_gate_proj", "wo": "o_proj",
            "w_decay": "decay_proj", "w_beta": "beta_proj",
            "decay.A_log": "A_log", "decay.dt_bias": "dt_bias",
            "indexer.weights_proj": "indexer_weights_proj", "indexer.wk": "indexer_wk",
            "indexer.wq_b": "indexer_wq_b", "indexer.k_norm": "indexer_k_norm",
            "indexer.q_input_norm": "indexer_q_input_norm",
        }
        top = {
            "tok_embeddings.weight": f"{LM}.embed_tokens.weight",
            "norm.weight": f"{LM}.norm.weight",
            "output.weight": "lm_head.weight",
            "wide_residual_readout.read_logit": f"{LM}.wide_residual_readout.read_logit",
        }

        for name, rec in self.file.index.items():
            if name in top:
                self.records[top[name]] = rec
                self.record_base[top[name]] = self.file.base
                continue
            if name.startswith("vision_language_adapter."):
                continue
            head, sub, rest = name.split(".", 2)
            if head != "layers" or int(sub) not in owner:
                raise ValueError(f"Unexpected tensor in T-REX file: {name}")
            prefix = f"{LM}.layers.{owner[int(sub)]}."
            rest = rest.replace("writer.discount.retention_logit", "writer.retention_logit")
            if rest.startswith("attention."):
                rest = rest[len("attention."):]
                for old, new in mixer.items():
                    if rest == old or rest.startswith(old + "."):
                        rest = new + rest[len(old):]
                        break
                key = prefix + "mixer." + rest
            elif rest.startswith(("attention_norm.", "attention_connection.", "ffn_norm.", "ffn_connection.")):
                key = prefix + rest
            elif rest.startswith("ffn.ffn."):
                key = prefix + "ffn." + rest[len("ffn.ffn."):]
            else:
                key = prefix + "ffn." + rest.replace("shared_experts.w", "shared_w")
            self.records[key] = rec
            self.record_base[key] = self.file.base

        for name, rec in self.file.vision_index.items():
            self.records[name] = rec
            self.record_base[name] = self.file.vision_base

        for entry in self.file.header["moe_layers"]:
            header = entry["header"]
            if isinstance(header, str):
                header = json.loads(header)
            assert header["table_name"] == "T128_GAUSS_I8", f"unknown CPTC table {header['table_name']}"
            self.moe[f"{LM}.layers.{owner[entry['sublayer']]}.ffn"] = (entry, header)

    # ------------------------------------------------------------------ T-REX specific access

    def is_cptc16(self, key: str) -> bool:
        rec = self.records.get(key)
        return rec is not None and rec["fmt"] == "cptc16_dense"

    def _record_load(self, started: float, *tensors):
        elapsed = time.time() - started
        self.metrics.bytes_loaded += sum(t.numel() * t.element_size() for t in tensors)
        self.metrics.time_elapsed += elapsed
        self.metrics.total_open_elapsed += elapsed
        self.metrics.direct_tensors += 1

    def release_expert_cache(self):
        """Frees the VRAM the MoE expert cache holds. It fills up again as the text model decodes"""
        if self.expert_store is not None:
            self.expert_store.release_ring()
            torch.cuda.empty_cache()

    def get_cptc16(self, key: str, device: torch.device) -> dict:
        started = time.time()
        rec = self.records[key]
        base = self.record_base[key]
        rows, cols = rec["shape"]
        tiles = self.file.part(rec["tiles"], base)
        assert tiles.numel() % ((rows // 16) * (cols // 16) * 4) == 0, f"bad tile size for {key}"
        weight = {
            "rows": rows,
            "cols": cols,
            "rate_id": rec["rate_id"],
            "l_bits": rec["l_bits"],
            "tiles": tiles.to(device),
            "su": self.file.part(rec["su"], base).view(torch.half).to(device),
            "sv": self.file.part(rec["sv"], base).view(torch.half).to(device),
        }
        self._record_load(started, weight["tiles"], weight["su"], weight["sv"])
        return weight

    def df11_planes(self, key: str) -> tuple:
        rec = self.records[key]
        base = self.record_base[key]
        assert rec["fmt"] == "df11_g128", f"{key} is {rec['fmt']}, not DF11"
        N, K = rec["shape"]
        G = K // 128
        plane_a = self.file.part(rec["plane_a"], base).view(N, K)
        plane_e = self.file.part(rec["plane_e"], base).view(torch.int32).view(N, G, 12)
        emax = self.file.part(rec["emax"], base).view(N, G)
        return plane_a, plane_e, emax

    def moe_layer(self, key: str):
        return self.moe.get(key)

    # ------------------------------------------------------------------ SafetensorsCollection API

    def has_tensor(self, key: str):
        return key in self.records

    def has_tensor_group(self, key: str | list, subkeys: list):
        if isinstance(key, list):
            return all(self.has_tensor_group(k, subkeys) for k in key)
        return all(
            any(f"{key}.{sk}" in self.records for sk in ([s] if isinstance(s, str) else s))
            for s in subkeys
        )

    def _decode(self, key: str, device: torch.device) -> torch.Tensor:
        rec = self.records[key]
        base = self.record_base[key]
        match rec["fmt"]:
            case "raw":
                dtype = {"bfloat16": torch.bfloat16, "float16": torch.half, "float32": torch.float}[rec["dtype"]]
                return self.file.part(rec["data"], base).view(dtype).view(rec["shape"]).to(device)
            case "df11_g128":
                plane_a, plane_e, emax = self.df11_planes(key)
                N, K = plane_a.shape
                out = torch.empty((N, K), dtype = torch.bfloat16, device = device)
                work = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
                if device.type == "cuda":
                    work = device
                for r0 in range(0, N, 4096):
                    r1 = min(r0 + 4096, N)
                    out[r0:r1] = df11_decode(
                        plane_a[r0:r1].to(work), plane_e[r0:r1].to(work), emax[r0:r1].to(work)
                    ).to(device)
                return out
            case "int8_row":
                rows = rec["shape"][0]
                q = self.file.part(rec["q"], base).view(torch.int8).view(rec["shape"]).to(device)
                scale = self.file.part(rec["scale"], base).view(torch.float).view(rows, 1).to(device)
                return (q.float() * scale).to(torch.bfloat16)
            case other:
                raise ValueError(f"{key}: tensor format {other} can't be fetched as a plain tensor")

    def get_tensor(
        self,
        key: str,
        device: torch.device | None = None,
        optional: bool = False,
        allow_bf16: bool = False,
        float2half: bool = False,
        no_defer: bool = False,
        transpose: bool = False,
        pad_to: tuple = None,
        fidx: int = None,
        arena: bool = True,
    ) -> torch.Tensor | None:
        if key not in self.records:
            if optional:
                return None
            raise ValueError(f"Required tensor {key} not found in {self.file.path}")
        assert fidx is None, "fused tensors don't occur in T-REX files"
        started = time.time()
        tensor = self._decode(key, torch.device(device if device is not None else "cpu"))
        if (tensor.dtype == torch.bfloat16 and not allow_bf16) or (tensor.dtype == torch.float and float2half):
            tensor = tensor.to(torch.half)
        if transpose:
            tensor = tensor.T
        if pad_to is not None and tuple(pad_to) != tuple(tensor.shape):
            padded = torch.zeros(pad_to, dtype = tensor.dtype, device = tensor.device)
            padded[tuple(slice(0, s) for s in tensor.shape)].copy_(tensor)
            tensor = padded
        tensor = tensor.contiguous()
        self._record_load(started, tensor)
        return tensor

    def get_tensors(self, prefix: str, device: torch.device | None = None, **kwargs):
        return {
            k: self.get_tensor(k, device, **kwargs)
            for k in self.records if k == prefix or k.startswith(prefix + ".")
        }

    def get_tensor_handle(self, key: str, optional: bool = False):
        if optional:
            return None
        raise NotImplementedError("Streaming from disk is not supported for T-REX files")

    def get_codebook_marker(self, key: str, value: int):
        return None

    def get_tensor_size(self, key: str, optional: bool = False):
        rec = self.records.get(key)
        if rec is None:
            if optional:
                return 0
            raise ValueError(f"Required tensor {key} not found in {self.file.path}")
        return sum(v[1] for k, v in rec.items() if k in ("data", "tiles", "su", "sv", "plane_a", "plane_e", "emax", "q", "scale"))

    def get_tensor_sizes(self, prefix: str):
        return [self.get_tensor_size(k) for k in self.records if k == prefix or k.startswith(prefix + ".")]

    def list_tensors(self, prefix: str = "", *args, **kwargs):
        return [k for k in self.records if k.startswith(prefix)]

    def find_stc(self, key):
        return self

    def max_key_len(self):
        return max(len(k) for k in self.records)

    # Loads are immediate, so the deferred-load brackets have nothing to do
    def begin_deferred_load(self, arena: bool = True):
        self.deferred_mode = True

    def end_deferred_load(self, keep_snapshot: bool = False):
        self.deferred_mode = False

    def commit_deferred_load(self):
        pass

    def abort_deferred_load(self):
        self.deferred_mode = False

    @contextmanager
    def eager_load(self):
        yield

    def release_arena(self, device: int | None = None):
        pass

    def release_file(self, filename: str):
        pass

    def close(self):
        pass
