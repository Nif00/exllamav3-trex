from __future__ import annotations
import torch
from ...ext import exllamav3_ext as ext


class LinearTREX:
    """
    Linear layer over a CPTC16 (T-REX dense) matrix. The weight stays compressed in VRAM and is decoded
    inside the matmul kernels, GEMV for a single row and tensor-core GEMM for longer chunks.
    """

    quant_type: str = "trex"

    def __init__(
        self,
        in_features: int,
        out_features: int,
        weight: dict,
        out_dtype: torch.dtype | None = None,
        key: str | None = None,
    ):
        assert (weight["rows"], weight["cols"]) == (out_features, in_features), \
            f"{key}: stored shape {(weight['rows'], weight['cols'])} != {(out_features, in_features)}"
        self.in_features = in_features
        self.out_features = out_features
        self.tiles = weight["tiles"]
        self.su = weight["su"]
        self.sv = weight["sv"]
        self.rate_id = weight["rate_id"]
        self.l_bits = weight["l_bits"]
        self.bias = None
        self.bc = None
        self.swap_device = None
        self.out_dtype = out_dtype
        self.key = key

    def unload(self):
        self.tiles = self.su = self.sv = None

    def get_tensors(self, key: str):
        raise NotImplementedError(f"{self.key}: T-REX weights can't be re-exported")

    def forward(
        self,
        x: torch.Tensor,
        params: dict,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        out_shape = x.shape[:-1] + (self.out_features,)
        x = x.reshape(-1, self.in_features)
        if x.dtype != torch.half:
            x = x.to(torch.half)
        x = x.contiguous()
        dtype = out_dtype or self.out_dtype or torch.half
        kernel_dtype = dtype if dtype in (torch.half, torch.float) else torch.float
        y = torch.empty((x.shape[0], self.out_features), dtype = kernel_dtype, device = x.device)
        rows = min(x.shape[0], 64)
        work_i8 = torch.empty((rows * self.in_features,), dtype = torch.int8, device = x.device)
        work_sc = torch.empty((rows * self.in_features // 64,), dtype = torch.float, device = x.device)
        ext.trex_linear(x, self.tiles, self.su, self.sv, self.rate_id, self.l_bits, y, work_i8, work_sc)
        if kernel_dtype != dtype:
            y = y.to(dtype)
        return y.view(out_shape)
