# SPDX-License-Identifier: Apache-2.0
"""Muse Glimmer weights in formats other than the pinned NVFP4 release (`HIBANA_MUSE_WEIGHTS`): Meta's BF16 checkpoint, or
one of the same model whose projections are each stored in the 3-bit format (`kernels/w3.py`), NVFP4, FP8 or BF16.

Activations stay BF16, but for the 3-bit products, whose kernel reads them in E4M3 per 32-group."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

from hibana.engine.config import current
from hibana.kernels import fp4, w3
from hibana.kernels.flashnext_fused import silu_mul_quant_groups
from hibana.kernels.muse import row_dots, silu_mul
from hibana.model.muse import prefill
from hibana.model.muse.config import INTERMEDIATE_SIZE
from hibana.model.muse.linear import PackedLinear


class Folder:
    """The tensors of every safetensors file under a directory (`SnapshotWeights`' interface)."""

    def __init__(self, root: Path):
        self._handles = [safe_open(str(f), framework="pt", device="cpu") for f in sorted(root.rglob("*.safetensors"))]
        if not self._handles:
            raise FileNotFoundError(f"no *.safetensors under {root}")
        self._at = {name: h for h in self._handles for name in h.keys()}

    def __contains__(self, name: str) -> bool:
        return name in self._at

    def get(self, name: str) -> torch.Tensor:
        return self._at[name].get_tensor(name).clone()  # into RAM first, as SnapshotWeights.get

    def close(self) -> None:
        """The mappings stay open: a layer's tensors are spread over the files."""


class Dense:
    def __init__(self, weight: torch.Tensor):
        self.weight = weight
        self.out_features, self.in_features = weight.shape
        self.bytes = weight.numel() * 2

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight)


class Bytes:
    """An FP8 matrix with a scale per output (the keys and values, 1.4% of the weights): decode and verification rows read
    its bytes, a prefill chunk the same weights in BF16."""

    def __init__(self, codes: torch.Tensor, scale: torch.Tensor, weight: torch.Tensor):
        self.codes, self.scale, self.weight = codes, scale, weight
        self.out_features, self.in_features = weight.shape
        self.bytes = codes.numel()

    @classmethod
    def load(cls, weight: torch.Tensor, scale: torch.Tensor) -> Bytes:
        return cls(fp4.pack_fp8(weight), scale, (weight.float() * scale[:, None]).to(torch.bfloat16))

    def above(self, other: Bytes) -> Bytes:
        return Bytes(torch.cat([self.codes, other.codes], 1), torch.cat([self.scale, other.scale]), torch.cat([self.weight, other.weight]))

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return fp4.fp8_linear(x, self.codes, self.scale) if x.shape[0] <= fp4.FP8_ROWS else F.linear(x, self.weight)


class ThreeBit:
    """A calibrated 3-bit matrix."""

    def __init__(self, weight: w3.W3Weight):
        self.weight = weight
        self.out_features, self.in_features, self.bytes = weight.out_features, weight.in_features, weight.bytes

    def __call__(self, x: torch.Tensor, scale: torch.Tensor | None = None) -> torch.Tensor:
        """x BF16, or E4M3 with its scale per 32-group."""
        if scale is None:
            x, scale = w3.quant_groups(x)
        if x.shape[0] <= w3.MAX_ROWS:
            return w3.w3_linear(x, self.weight, scale)
        if self.out_features % 256:  # the prefill kernel takes columns in 256s (not the head's, nor all of the draft's)
            return torch.cat([w3.w3_linear(a, self.weight, b) for a, b in zip(x.split(w3.MAX_ROWS), scale.split(w3.MAX_ROWS))])
        return w3.w3_prefill(x, self.weight, scale)


class Stacked:
    """Projections of one input in formats of their own; 3-bit or FP8 neighbours are one product. Returns the products'
    outputs, which `columns` splits by projection: side by side in one tensor they were a copy of every one of them."""

    def __init__(self, parts):
        self.parts = []
        for part in parts:
            if self.parts and isinstance(part, ThreeBit) and isinstance(self.parts[-1], ThreeBit):
                part = ThreeBit(w3.cat_rows(self.parts.pop().weight, part.weight)[0])
            elif self.parts and isinstance(part, Bytes) and isinstance(self.parts[-1], Bytes):
                part = self.parts.pop().above(part)
            self.parts.append(part)
        self.bytes = sum(p.bytes for p in self.parts)

    def __call__(self, x: torch.Tensor) -> list[torch.Tensor]:
        return [p(x) for p in self.parts]


def columns(out: torch.Tensor | list[torch.Tensor], widths: list[int]) -> list[torch.Tensor]:
    """The projections of `widths` columns, in order, as views of a product's output or of `Stacked`'s."""
    parts, views, at = [out] if isinstance(out, torch.Tensor) else list(out), [], 0
    for width in widths:
        if at == parts[0].shape[1]:
            parts, at = parts[1:], 0
        views.append(parts[0][:, at:at + width])
        at += width
    return views


class ShortHead:
    """The BF16 vocabulary head read through a 3-bit copy: the copy scores every token, and the BF16 rows score its
    RESCORE best again, so every token near the top has its BF16 logit for a fifth of the bytes."""

    RESCORE = 128

    def __init__(self, weight: torch.Tensor):
        from hibana.proposers.draft_head import pack_rows
        rows, cols = weight.shape
        self.weight = weight
        padded = lambda a, b: F.pad(weight[a:b].float(), (0, 0, 0, max(0, b - rows)))  # noqa: E731
        self.copy = ThreeBit(pack_rows(padded, rows + -rows % 128, cols))  # whole row blocks of the 3-bit kernel
        self.out_features, self.in_features, self.bytes = rows, cols, self.copy.bytes

    def _shortlist(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = self.copy(x.contiguous())[:, :self.out_features]
        best = logits.topk(self.RESCORE, dim=-1, sorted=False).indices
        return logits, best, row_dots(x, self.weight, best)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        logits, best, exact = self._shortlist(x)
        return logits.scatter_(1, best, exact)

    def topk(self, x: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
        """(BF16 values, ids), each [..., k]: what the DFlash2 selector reads (`proposers/draft_head.py`)."""
        _, best, exact = self._shortlist(x.reshape(-1, self.in_features))
        values, order = exact.topk(k, dim=-1)
        return values.view(*x.shape[:-1], k), best.gather(-1, order).view(*x.shape[:-1], k)


def linear(w: Folder, prefix: str, device: torch.device):
    get = lambda part: w.get(f"{prefix}.{part}").to(device)  # noqa: E731
    if f"{prefix}.planes" in w:
        planes, levels = get("planes").view(torch.uint32), w3.CODEBOOKS["lloyd"]
        return ThreeBit(w3.W3Weight(planes, get("scales"), get("row_scale"), planes.shape[0] * 32, planes.shape[1] * w3.CHUNK,
                                    levels, w3.lut_of(levels)))
    if f"{prefix}.weight_scale_2" in w:
        return PackedLinear.load(w, [prefix], device)
    if f"{prefix}.weight_fp8" in w:
        return Bytes.load(get("weight_fp8").view(torch.float8_e4m3fn), get("row_scale").float())
    return Dense(get("weight").to(torch.bfloat16))


def head(w: Folder, device: torch.device):
    weight = w.get("lm_head.weight").to(device, torch.bfloat16)
    return ShortHead(weight) if current().muse_lm_head == "w3" else Dense(weight)


class Mlp:
    def __init__(self, w: Folder, prefix: str, device: torch.device):
        self.gate_up = Stacked([linear(w, f"{prefix}.{name}_proj", device) for name in ("gate", "up")])
        self.down = linear(w, f"{prefix}.down_proj", device)
        kind = current().muse_prefill
        self.wide = (None if kind == "exact" else prefill.Fp8Mlp(w, prefix, device) if kind == "fp8"
                     else prefill.fp4_mlp(w, prefix, device, INTERMEDIATE_SIZE))
        self.into = None if self.wide is None else self.wide.into

    def __call__(self, x: torch.Tensor | None, prequantized: tuple[torch.Tensor, torch.Tensor] | None = None) -> torch.Tensor:
        """x BF16, or None with `prequantized`: a prefill chunk in the format `into`."""
        if prequantized is not None:
            return self.wide(None, prequantized=prequantized)
        gate, up = columns(self.gate_up(x), [INTERMEDIATE_SIZE] * 2)
        if isinstance(self.down, ThreeBit):
            return self.down(*silu_mul_quant_groups(gate, torch_chain=True, up=up))
        return self.down(silu_mul(gate, up))
