"""Weight-only GEMMs of decode and verify rows (csrc/fp4_gemm.cu): BF16 activations and either NVFP4 weights as FlashInfer's
CuTe DSL kernel packs them (its bits, but for activations under 2^-14), or E4M3 weights with a scale per output column."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import torch

from hibana.kernels.w3 import _workspace

# (configuration, splits of K) by the most rows, for [N, K]: csrc/fp4_gemm.cu's tilings, MT * 1000 + WM * 100 + WN * 10 +
# STAGES, the fastest on one GB10 with the weights cycled past L2; None: FlashInfer's kernel. At 1-16 rows 230-247 GB/s, where a
# bare read gets 240 and FlashInfer's 160-239; at 64 rows its [6656, 19968] took 380 us, these blocks in one wave of 48 SMs 333.
# Every unsplit tiling gives the same bits.
NARROW = 1126, 1
TILINGS = {
    (39936, 6656): {32: (4183, 1), 48: (4183, 1), 64: (4183, 1)},
    (19968, 6656): {32: (2144, 1), 48: (3144, 1), 64: (4183, 1)},
    (6656, 19968): {32: (2144, 1), 48: (3144, 1), 64: (2283, 3)},
    (6656, 4096): {32: (1214, 1), 48: (3144, 1), 64: None},
    (8192, 6656): {32: (2144, 1), 48: (3144, 1), 64: (4144, 1)},
    (4096, 6656): {32: NARROW, 48: NARROW, 64: None},
    # the NVFP4 release's q|k|v|gate and output, the draft's input
    (8704, 6656): {32: (1214, 1), 48: (2244, 1), 64: (2244, 1)},
    (202112, 6656): {32: (1214, 1), 48: (2224, 1), 64: (2224, 1)},
    (6656, 33280): {32: (2144, 1), 48: (3144, 1), 64: (2283, 3)},
}
MIN_COLUMNS = 4096  # its 128-column blocks leave SMs idle on a narrow output: 50 us against 22 on [512, 6656]
FP8_ROWS = 64
FP8_TILINGS = {16: (1116, 8), 32: (1114, 8), 64: (1114, 4)}  # [512, 6656]: 16, 17 and 19 us; the BF16 product takes 33 at 16 rows


@lru_cache(maxsize=1)
def _module():
    from hibana.kernels.builds import load_cuda_extension
    return load_cuda_extension("hibana_fp4_gemm", Path(__file__).resolve().parent / "csrc" / "fp4_gemm.cu")


def tiling(n: int, k: int, m: int) -> tuple[int, int] | None:
    """(configuration, splits) for an [m, k] x [k, n] product, or None for FlashInfer's kernel."""
    if m <= 16:
        return NARROW if n >= MIN_COLUMNS else None
    return next((chosen for most, chosen in TILINGS.get((n, k), {}).items() if m <= most), None)


def fp4_linear(x: torch.Tensor, codes: torch.Tensor, scales: torch.Tensor, gain: torch.Tensor, out: torch.Tensor,
               tiling: tuple[int, int] = NARROW) -> None:
    """out [M, N] = gain * x [M, K] @ W^T; codes [K / 16, 2 N] int32 and scales [K / 16, N] uint8 from
    `prepare_bf16_fp4_weights`, N a multiple of 128 and K of 64."""
    config, splits = tiling
    ws, counters = _workspace(x.device, splits * out.numel() if splits > 1 else 0, out.shape[1] // 64 * -(-len(x) // 16))
    _module().fp4_gemm(x, codes, scales, gain, out, config, splits, ws, counters)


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
    config, splits = next(chosen for most, chosen in FP8_TILINGS.items() if m <= most)
    ws, counters = _workspace(x.device, splits * m * n, n // 64 * -(-m // 16))
    _module().fp8_gemm(x, codes, scale, out, config, splits, ws, counters)
    return out
