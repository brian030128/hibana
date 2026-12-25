"""Weight-only GEMMs of decode and verify rows (csrc/fp4_gemm.cu): BF16 activations and either NVFP4 weights as FlashInfer's
CuTe DSL kernel packs them (its bits, but for activations under 2^-14), or E4M3 weights with a scale per output column."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import torch

from hibana.kernels.w3 import _workspace

# One GB10, weights cycled past L2: 230-247 GB/s at 1-16 rows, where a bare read gets 240 and FlashInfer's kernel 160-239.
# At 32 rows that one is the faster.
MAX_ROWS = 16
MIN_COLUMNS = 4096  # its 128-column blocks leave SMs idle on a narrow output: 50 us against 22 on [512, 6656]
FP8_ROWS, FP8_SPLITS = 64, 8  # [512, 6656]: 16 us at 16 rows against 33 for the BF16 product


@lru_cache(maxsize=1)
def _module():
    from hibana.kernels.builds import load_cuda_extension
    return load_cuda_extension("hibana_fp4_gemm", Path(__file__).resolve().parent / "csrc" / "fp4_gemm.cu")


def fp4_linear(x: torch.Tensor, codes: torch.Tensor, scales: torch.Tensor, gain: torch.Tensor, out: torch.Tensor) -> None:
    """out [M, N] = gain * x [M, K] @ W^T; codes [K / 16, 2 N] int32 and scales [K / 16, N] uint8 from
    `prepare_bf16_fp4_weights`, N a multiple of 128 and K of 64."""
    _module().fp4_gemm(x, codes, scales, gain, out)


def pack_fp8(weight: torch.Tensor) -> torch.Tensor:
    """E4M3 [N, K] -> uint8 [K / 16, 16 N]: per 16 k and 64 rows of W, 16 bytes a lane of two warps (four rows 16 apart, k
    2 t, 2 t + 1, 2 t + 8 and 2 t + 9)."""
    n, k = weight.shape
    fragments = weight.view(torch.uint8).view(n // 64, 4, 2, 8, k // 16, 2, 4, 2)
    return fragments.permute(4, 0, 2, 3, 6, 1, 5, 7).reshape(k // 16, 16 * n).contiguous()


def fp8_linear(x: torch.Tensor, codes: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """x [M, K] BF16 @ W^T * scale [N] FP32, codes from `pack_fp8`, for M <= FP8_ROWS; N a multiple of 64 and K of 512."""
    m, n = x.shape[0], scale.shape[0]
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    ws, counters = _workspace(x.device, FP8_SPLITS * m * n, n // 64 * -(-m // 16))
    _module().fp8_gemm(x, codes, scale, out, FP8_SPLITS, ws, counters)
    return out
