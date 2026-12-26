from __future__ import annotations
from typing_extensions import override
import numpy as np
import torch
from ..model.config import Config
from ..ext import exllamav3_ext as ext
from . import Module
from .linear import Linear
from .rmsnorm import RMSNorm
from .mlp import MLP
from .trex_experts import ExpertStore, ADMIT_TOKENS

# Upper bounds for one upload-and-decode wave: experts resident on the GPU, and (token, expert) jobs
WAVE_EXPERTS = 64
WAVE_JOBS = 2048

LATENT_DIM = 768
HIDDEN_DIM = 4096


class TrexSparseMLP(Module):
    """
    Latent-space MoE layer of a T-REX checkpoint: the counterpart of BlockSparseMLP for CPTC16
    expert slabs, which stay in the .trex file (and the OS page cache). The experts the router picks
    are brought to the GPU through the ExpertStore that all layers share.

    Routing is DeepSeek-V3 style (sigmoid scores, additive selection bias, renormalized weights of
    the unbiased scores), experts run y2 = W2 @ clamped_relu2(W1 @ latent).
    """

    def __init__(
        self,
        config: Config,
        key: str,
        hidden_size: int,
        num_experts: int,
        num_experts_per_tok: int,
        expert_hidden_dim: int,
        latent_size: int,
        routed_scaling_factor: float,
        act_limit: float,
        routed_latent_norm: RMSNorm,
        shared_experts: MLP | None,
        alt_residual_channel: bool,
    ):
        super().__init__(config, key, None)
        assert (latent_size, expert_hidden_dim) == (LATENT_DIM, HIDDEN_DIM), \
            "The CPTC16 expert kernels are built for latent 768 / hidden 4096"
        assert act_limit == 16.0, "The CPTC16 expert kernels are built for a tanh clamp of 16"
        assert routed_latent_norm is not None

        self.hidden_size = hidden_size
        self.num_experts = num_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.routed_scaling_factor = routed_scaling_factor
        self.alt_residual_channel = alt_residual_channel
        self.tp_reduce = False

        self.routing_gate = Linear(
            config = config,
            key = f"{key}.gate",
            in_features = hidden_size,
            out_features = num_experts,
            out_dtype = torch.float,
            pad_to = 1,
        )
        self.latent_in = Linear(
            config = config,
            key = f"{key}.routed_expert_down_proj",
            in_features = hidden_size,
            out_features = latent_size,
            out_dtype = torch.half,
        )
        self.latent_out = Linear(
            config = config,
            key = f"{key}.routed_expert_up_proj",
            in_features = latent_size,
            out_features = hidden_size,
            out_dtype = torch.float,
        )
        self.routed_latent_norm = routed_latent_norm
        self.shared_experts = shared_experts

        self.register_submodule(self.routing_gate)
        self.register_submodule(self.latent_in)
        self.register_submodule(self.routed_latent_norm)
        self.register_submodule(self.latent_out)
        if shared_experts is not None:
            self.register_submodule(shared_experts)

        self.router_biases = None
        self.expert_table = None    # int64 [E, 9]: parts relative to the slab, then rates
        self.slab_offset = None     # file offset of each expert's slab
        self.slab_bytes = None

    @override
    def optimizer_targets(self):
        return []

    @override
    def load(self, device: torch.device, **kwargs):
        super().load(device, **kwargs)
        stc = self.config.stc
        self.router_biases = stc.get_tensor(f"{self.key}.router_biases", device)
        assert self.router_biases.shape == (self.num_experts,)

        layer = stc.moe_layer(self.key)
        assert layer is not None, f"No expert slab for {self.key} in the T-REX file"
        entry, header = layer
        experts = sorted(header["experts"], key = lambda e: e["id"])
        assert [e["id"] for e in experts] == list(range(self.num_experts))

        parts = ("w1_tiles", "w1_su", "w1_sv", "w2_tiles", "w2_su", "w2_sv")
        table = torch.zeros((self.num_experts, 9), dtype = torch.int64)
        self.slab_offset = []
        self.slab_bytes = []
        for i, e in enumerate(experts):
            start = entry["offset"] + e["slab_off"]
            assert start + e["slab_bytes"] <= stc.file.file_size, f"{self.key}: expert slab past end of file"
            for c, name in enumerate(parts):
                off, length = e[name]
                assert off >= 0 and off + length <= e["slab_bytes"] and off % 4 == 0, \
                    f"{self.key}: bad part {name} of expert {i}"
                table[i, c] = off
            for c, (rid, out_dim, in_dim) in enumerate((
                (e["w1_rid"], HIDDEN_DIM, LATENT_DIM),
                (e["w2_rid"], LATENT_DIM, HIDDEN_DIM),
            )):
                words = 2 * (6 + rid)
                assert e[parts[3 * c]][1] == (out_dim // 16) * (in_dim // 16) * words * 4, \
                    f"{self.key}: tile size of expert {i} doesn't match rate {rid}"
                assert e[parts[3 * c + 1]][1] == in_dim * 2 and e[parts[3 * c + 2]][1] == out_dim * 2
                table[i, 6 + c] = rid
            table[i, 8] = e["l_bits"]
            self.slab_offset.append(start)
            self.slab_bytes.append(e["slab_bytes"])
        self.expert_table = table
        self._store(device)

    def _store(self, device: torch.device) -> ExpertStore:
        stc = self.config.stc
        if stc.expert_store is None:
            sizes = [e["slab_bytes"] for _, header in stc.moe.values() for e in header["experts"]]
            stc.expert_store = ExpertStore(stc.file.path, device, WAVE_EXPERTS, max(sizes), sum(sizes))
        return stc.expert_store

    @override
    def unload(self):
        super().unload()
        self.router_biases = None
        self.expert_table = None
        stc = self.config.stc
        if stc.expert_store is not None:
            stc.expert_store.close()
            stc.expert_store = None

    def _route(self, y: torch.Tensor, params: dict) -> tuple:
        """Expert ids [T, k] on the host and their weights [T, k] on the device"""
        logits = self.routing_gate.forward(y, params, out_dtype = torch.float)
        scores = torch.sigmoid(logits.float())
        selected = torch.topk(scores + self.router_biases, k = self.num_experts_per_tok, dim = -1).indices
        weights = scores.gather(-1, selected)
        weights = weights / (weights.sum(dim = -1, keepdim = True) + 1e-20) * self.routed_scaling_factor
        return selected.cpu(), weights

    def _fetch_experts(self, experts: list, device: torch.device, admit: bool) -> tuple:
        """Kernel table and buffer for the given experts of this layer"""
        store = self._store(device)
        offsets = store.fetch(
            [(self.key, e) for e in experts],
            [self.slab_offset[e] for e in experts],
            [self.slab_bytes[e] for e in experts],
            admit,
        )
        table = self.expert_table[experts].clone()
        table[:, :6] += torch.tensor(offsets, dtype = torch.int64).unsqueeze(-1)
        return table, store.buffer

    def _routed(self, latent: torch.Tensor, selected: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """Weighted sum of the selected experts' outputs, fp32 [T, 768]"""
        T, k = selected.shape
        device = latent.device
        out = torch.zeros((T, LATENT_DIM), dtype = torch.float, device = device)

        # Jobs grouped by expert, so tokens sharing an expert share its weight decode
        flat = selected.numpy().reshape(-1)
        order = np.argsort(flat, kind = "stable")
        job_expert = flat[order]
        job_tok = (order // k).astype(np.int32)
        job_weight = weights.reshape(-1)[torch.from_numpy(order).to(device)]

        experts, first = np.unique(job_expert, return_index = True)
        first = np.append(first, len(job_expert))
        u0 = 0
        while u0 < len(experts):
            u1 = u0 + 1
            while u1 < len(experts) and u1 - u0 < WAVE_EXPERTS and first[u1 + 1] - first[u0] <= WAVE_JOBS:
                u1 += 1
            j0, j1 = int(first[u0]), int(first[u1])
            n = j1 - j0
            table, slabs = self._fetch_experts(experts[u0:u1].tolist(), device, T <= ADMIT_TOKENS)
            local = np.searchsorted(experts[u0:u1], job_expert[j0:j1]).astype(np.int32)
            toks = torch.from_numpy(job_tok[j0:j1].copy())
            y2 = torch.empty((n, LATENT_DIM), dtype = torch.float, device = device)
            work = torch.empty((ext.trex_moe_workspace_size(n),), dtype = torch.uint8, device = device)
            ext.trex_moe_experts(latent, toks, torch.from_numpy(local), table, slabs, y2, work)
            out.index_add_(0, toks.to(device).long(), y2 * job_weight[j0:j1].unsqueeze(-1))
            u0 = u1
        return out

    @override
    def forward(
        self,
        x: torch.Tensor,
        params: dict,
        out_dtype: torch.dtype | None = None
    ) -> torch.Tensor:
        y = params["residual"] if self.alt_residual_channel else x
        shape = y.shape[:-1] + (self.hidden_size,)
        y = y.view(-1, self.hidden_size)

        selected, weights = self._route(y, params)
        latent = self.latent_in.forward(y, params, out_dtype = torch.half).contiguous()
        routed = self._routed(latent, selected, weights)
        routed = self.routed_latent_norm.forward(routed, params, out_dtype = torch.half)
        out = self.latent_out.forward(routed.to(torch.half), params, out_dtype = torch.float).view(shape)

        if self.shared_experts is not None:
            out += self.shared_experts.forward(x, params).view(shape)
        return out if out_dtype is None else out.to(out_dtype)
