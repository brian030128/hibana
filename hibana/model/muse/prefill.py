# SPDX-License-Identifier: Apache-2.0
"""Second copies of a mixed checkpoint's projections for prefill chunks (`HIBANA_MUSE_PREFILL`), in formats whose GEMMs run
near the tensor cores' rate: MXFP8 on both sides (`fp8`), or that for k, v and o and NVFP4 on both sides, Meta's path, for q,
the gate and the MLPs (`fp4`).

MXFP8, E4M3 with a power of two per 32, rounds the 3-bit weights by 2.7%. For NVFP4, the 3-bit levels 3.5, 2.25, 1.25 and
0.40625 lie near E2M1's 6, 4, 2 and 0.5 times 0.585; each group of 16 takes the map of levels onto levels and the E4M3 scale
with the least squared error (`kernels.muse.transcode`): 5.6% of the 3-bit matrix's norm, where 3 bits themselves left about
20%. NVFP4 matrices keep their codes, and their scales too unless a fused neighbour brings another tensor scale. This
checkpoint was not trained for FP4 activations: on real text they move the logits more than the rounded weights do. KL to the
exact prefill: 0.055 for `fp4` (o in NVFP4 too adds 0.008), 0.053 with q and the gate in MXFP8 too, 0.028 for `fp8`."""

from __future__ import annotations

import functools

import torch

from hibana.kernels import ops, w3
from hibana.kernels.muse import transcode
from hibana.kernels.mxfp8 import Mxfp8Linear, quantize_prefill
from hibana.model.muse.config import HEAD_DIM, NUM_ATTENTION_HEADS, NUM_KV_HEADS
from hibana.weights.modelopt import load_nvfp4_linear, unpack_fp4

LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)  # E2M1's magnitudes by code
RATIO = 0.585  # E2M1 units per 3-bit level
INPUT_SCALE = 0.125  # activations up to 6 x 448 / 8 keep their size; the scales below 2^-6 x 6 / 8 lose bits
ROWS = 2048  # rows re-encoded at once
MIN_ROWS = 64  # a prefill call of more rows is a chunk; a smaller one reads the weights that decoding reads


def encode(x: torch.Tensor, scale: torch.Tensor, gain: float, steps: int = 3) -> tuple[torch.Tensor, torch.Tensor]:
    """x [N, K] FP32 as E2M1 codes and E4M3 scales in units of `gain`, the best of the 2 `steps` + 1 scales nearest `scale`
    [N, K / 16]."""
    n, k = x.shape
    levels = torch.tensor(LEVELS, device=x.device)
    middles, x = (levels[1:] + levels[:-1]) / 2, x.view(n, k // 16, 16)
    near = (scale / gain).clamp(max=448).to(torch.float8_e4m3fn).view(torch.uint8).int()
    best = None
    for step in range(-steps, steps + 1):
        s = (near + step).clamp(1, 0x7E).to(torch.uint8)
        real = s.view(torch.float8_e4m3fn).float()[..., None] * gain
        q = torch.bucketize(x.abs() / real, middles, out_int32=True)
        error = (levels[q] * real - x.abs()).square_().sum(-1)
        if best is None:
            best, codes, scales = error, q, s
        else:
            better = error < best
            best, scales = torch.where(better, error, best), torch.where(better, s, scales)
            codes = torch.where(better[..., None], q, codes)
    codes = (codes | (x < 0).int() << 3).view(n, k // 2, 2)
    return (codes[..., 0] | codes[..., 1] << 4).to(torch.uint8), scales


@functools.lru_cache(maxsize=1)
def _ways(codebook: tuple[float, ...]) -> tuple[list[list[int]], list[list[float]]]:
    """The ways the four |levels| of a 3-bit codebook fall on E2M1's as the scale between them runs from 0.35 to 1: each
    one's E2M1 codes and their magnitudes."""
    codes = []
    for step in range(400):
        ratio = 0.35 ** (1 - step / 399)
        near = [min(range(8), key=lambda i: abs(LEVELS[i] - level / ratio)) for level in codebook[4:]]
        if near not in codes:
            codes.append(near)
    return codes, [[LEVELS[c] for c in near] for near in codes]


class Nvfp4Copies:
    """The mixed checkpoint `w` as `modelopt.load_nvfp4_linear` reads an NVFP4 one."""

    def __init__(self, w, device: torch.device):
        self.w, self.device, self._made = w, device, {}

    def fuse(self, prefixes: list[str]) -> None:
        """Encode the projections of one product, under one tensor scale."""
        gains = [self.w.get(f"{p}.weight_scale_2").item() for p in prefixes if f"{p}.weight_scale_2" in self.w]
        packed = {p: self._three_bit(p) for p in prefixes if f"{p}.planes" in self.w}
        top = max([w3.group_scales(m).max().item() * RATIO for m in packed.values()], default=0.0)
        gain = next((g for g in gains if g * 448 >= top), top / 400)
        for p in prefixes:
            if p in packed:
                codes, scales = transcode(packed[p], gain, *_ways(packed[p].codebook))
            else:
                codes, scales = (self.w.get(f"{p}.{part}").to(self.device) for part in ("weight", "weight_scale"))
                own = self.w.get(f"{p}.weight_scale_2").item()
                if own != gain:
                    real = scales.view(torch.float8_e4m3fn).float() * own
                    parts = [encode(unpack_fp4(c, s), s, gain) for c, s in zip(codes.split(ROWS), real.split(ROWS))]
                    codes, scales = (torch.cat(t) for t in zip(*parts))
            self._made |= {f"{p}.weight": codes, f"{p}.weight_scale": scales.view(torch.float8_e4m3fn),
                           f"{p}.weight_scale_2": torch.tensor(gain), f"{p}.input_scale": torch.tensor(INPUT_SCALE)}

    def _three_bit(self, prefix: str) -> w3.W3Weight:
        from hibana.model.muse.mixed import linear
        return linear(self.w, prefix, self.device).weight

    def get(self, name: str) -> torch.Tensor:
        return self._made[name]


def split(weight: w3.W3Weight, rows: int) -> list[w3.W3Weight]:
    """`weight`'s output rows in pieces of `rows`."""
    return [w3.W3Weight(p, s, r, len(r), weight.in_features, weight.codebook, weight.lut)
            for p, s, r in zip(weight.planes.split(rows // 32), weight.scales.split(rows // 32), weight.row_scale.split(rows))]


def dequantized(w, prefix: str, device: torch.device) -> torch.Tensor:
    from hibana.model.muse.mixed import linear
    if f"{prefix}.weight_scale_2" in w:
        codes, scales, gain = (w.get(f"{prefix}.{part}").to(device) for part in ("weight", "weight_scale", "weight_scale_2"))
        return unpack_fp4(codes, scales.view(torch.float8_e4m3fn)) * gain.float()
    weight = linear(w, prefix, device).weight
    return torch.cat([w3.dequantize(part) for part in split(weight, ROWS)]) if isinstance(weight, w3.W3Weight) else weight.float()


def mxfp8(w, prefixes: list[str], device: torch.device) -> Mxfp8Linear:
    return Mxfp8Linear.from_bf16(torch.cat([dequantized(w, p, device) for p in prefixes]))


class WideAttention:
    """An attention layer's products for prefill chunks. `into`: the formats its input comes in (`kernels.muse.sandwich`)."""

    def __init__(self, w, prefix: str, device: torch.device, kind: str):
        q, gate, k, v, o = (f"{prefix}.{name}_proj" for name in ("q", "gate", "k", "v", "o"))
        self.o = mxfp8(w, [o], device)
        if kind == "fp8":
            self.q_gate, self.into = mxfp8(w, [q, gate, k, v], device), "mxfp8"
            return
        copies = Nvfp4Copies(w, device)
        copies.fuse([q, gate])
        self.q_gate, self.kv = load_nvfp4_linear(copies, [q, gate], device), mxfp8(w, [k, v], device)
        self.into = self.q_gate.input_scale_inv, "mxfp8"

    def __call__(self, x) -> tuple[torch.Tensor, torch.Tensor]:
        """(q | gate, k | v)"""
        if self.into == "mxfp8":
            both = self.q_gate(None, prequantized=x)
            return both.split([2 * NUM_ATTENTION_HEADS * HEAD_DIM, 2 * NUM_KV_HEADS * HEAD_DIM], 1)
        return ops.nvfp4_linear(None, self.q_gate, prequantized=x[0]), self.kv(None, prequantized=x[1])


class Fp8Mlp:
    into = "mxfp8"

    def __init__(self, w, prefix: str, device: torch.device):
        self.gate_up, self.down = (mxfp8(w, [f"{prefix}.{name}_proj" for name in names], device) for names in (("gate", "up"), ("down",)))

    def __call__(self, _, prequantized) -> torch.Tensor:
        return self.down(None, prequantized=quantize_prefill(self.gate_up(None, prequantized=prequantized), gated=True))


def fp4_mlp(w, prefix: str, device: torch.device, intermediate_size: int):
    """The MLP on Meta's path: NVFP4 on both sides, SiLU-mul and the quantization in the gate|up product's epilogue."""
    from hibana.model.mlp import Mlp
    copies = Nvfp4Copies(w, device)
    copies.fuse([f"{prefix}.gate_proj", f"{prefix}.up_proj"])
    copies.fuse([f"{prefix}.down_proj"])
    return Mlp(copies, prefix, device, intermediate_size)
