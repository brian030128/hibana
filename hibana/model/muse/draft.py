# SPDX-License-Identifier: Apache-2.0
"""Muse Glimmer's published DFlash2 drafter: `ParallelDraftModel`'s backbone and selector with its projections in the
checkpoint's NVFP4 weights under BF16 activations, or in 3-bit copies (`HIBANA_MUSE_DRAFT`)."""

from __future__ import annotations

import torch
from safetensors import safe_open

from hibana.engine.config import current
from hibana.kernels import w3
from hibana.kernels.flashnext_fused import silu_mul_quant_groups
from hibana.kernels.mxfp8 import Mxfp8Linear, quantize_prefill
from hibana.model.muse.linear import PackedLinear
from hibana.model.muse.mixed import Dense, ShortHead, ThreeBit
from hibana.model.muse.prefill import MIN_ROWS
from hibana.model.parallel_draft import ParallelDraftModel
from hibana.weights.modelopt import unpack_fp4

# the served name -> its projections, stacked when they share a tensor scale
FUSED = {"self_attn.kv": ("self_attn.k_proj", "self_attn.v_proj"), "mlp.gate_up": ("mlp.gate_proj", "mlp.up_proj")}


class _Tensors:
    """`PackedLinear.load`'s view of the open checkpoint."""

    def __init__(self, source):
        self.get = lambda name: source.get_tensor(name).clone()


class MuseDraftModel(ParallelDraftModel):
    wide_fc = None  # an MXFP8 copy of the features' projection for prefill chunks (`HIBANA_MUSE_PREFILL`)

    def __init__(self, snapshot, target, max_context, *, precision="bf16"):
        if precision != "bf16":
            raise ValueError("Muse Glimmer's drafter serves its published NVFP4 weights; draft precision must be bf16")
        super().__init__(snapshot, target, max_context, precision=precision)
        if isinstance(target.lm_head, ShortHead):
            self.draft_head = target.lm_head
        elif current().draft_head == "w3" and isinstance(target.lm_head, Dense):
            self.draft_head = ShortHead(target.lm_head.weight)
        elif current().draft_head != "fp8":
            raise ValueError("Muse Glimmer's draft head is the target's (fp8) or a w3 copy of a BF16 one (HIBANA_MUSE_WEIGHTS)")
        self.packed, self.stacks = {}, {}  # stacks: 3-bit q|k|v by layer prefix
        with safe_open(str(snapshot / "model.safetensors"), framework="pt", device="cpu") as source:
            names = {n.removesuffix(".weight_scale") for n in source.keys() if n.endswith(".weight_scale")}
            groups = {"fc.weight": ("fc",)}
            for layer in range(self.layers):
                p = f"layers.{layer}."
                groups |= {p + out: tuple(p + m for m in members) for out, members in FUSED.items()}
                groups |= {f"{p}{m}.weight": (p + m,) for m in ("self_attn.q_proj", "self_attn.o_proj", "mlp.down_proj")}
            if {n for members in groups.values() for n in members} != names:
                raise ValueError("unexpected quantized tensors in the Muse Glimmer draft")
            if current().muse_draft != "nvfp4":
                for name in [n for n in self.weights if n.endswith("_conv.kernel_projection.weight")]:
                    self.packed[name] = [ThreeBit(w3.pack(self.weights.pop(name), fit_scales=True))]
            if current().muse_prefill != "exact":
                get = lambda part: source.get_tensor(f"fc.{part}").to(self.device)  # noqa: E731
                self.wide_fc = Mxfp8Linear.from_bf16(unpack_fp4(get("weight"), get("weight_scale")) * get("weight_scale_2").float())
            if current().muse_draft == "w3":
                self._pack_three_bit(source, groups)
                return
            for out, members in groups.items():
                gains = {float(source.get_tensor(m + ".weight_scale_2")) for m in members}
                parts = [members] if len(gains) == 1 else [(m,) for m in members]
                self.packed[out] = [PackedLinear.load(_Tensors(source), part, self.device) for part in parts]

    def _pack_three_bit(self, source, groups) -> None:
        """3-bit copies, one product a group; a layer's q and k|v are views of their stack."""
        get = lambda name: source.get_tensor(name).to(self.device)  # noqa: E731
        for out, members in groups.items():
            weight = torch.cat([unpack_fp4(get(m + ".weight"), get(m + ".weight_scale")) * get(m + ".weight_scale_2").float() for m in members])
            self.packed[out] = [ThreeBit(w3.pack(weight, fit_scales=True))]
        for layer in range(self.layers):
            q, kv = (f"layers.{layer}.self_attn.{name}" for name in ("q_proj.weight", "kv"))
            stack, *views = (ThreeBit(part) for part in w3.cat_rows(self.packed[q][0].weight, self.packed[kv][0].weight))
            self.stacks[f"layers.{layer}."] = stack
            self.packed[q], self.packed[kv] = ([view] for view in views)

    @staticmethod
    def read_weights(snapshot, cfg):
        """The tensors beside the packed projections."""
        with safe_open(str(snapshot / "model.safetensors"), framework="pt", device="cpu") as source:
            names = set(source.keys())
            packed = {n.removesuffix("_scale") for n in names if n.endswith(".weight_scale")}
            return {n: source.get_tensor(n).clone() for n in names if n not in packed and not n.endswith((".weight_scale", ".weight_scale_2"))}

    def _linear(self, x, name):
        if name not in self.packed:
            return super()._linear(x, name)
        rows = x.reshape(-1, x.shape[-1]).contiguous()
        if name == "fc.weight" and self.wide_fc is not None and len(rows) > MIN_ROWS:
            return self.wide_fc(None, prequantized=quantize_prefill(rows))
        return torch.cat([part(rows) for part in self.packed[name]], -1).view(*x.shape[:-1], -1)

    def _queries_kv(self, x, prefix):
        if not self.stacks:
            return super()._queries_kv(x, prefix)
        return self.stacks[prefix](x.contiguous()).split([self.heads * self.head_dim, 2 * self.kv_heads * self.head_dim], dim=-1)

    def _mlp(self, x, prefix):
        if not self.stacks:
            return super()._mlp(x, prefix)
        rows = self.packed[prefix + "mlp.gate_up"][0](x.reshape(-1, self.hidden).contiguous())
        return self.packed[prefix + "mlp.down_proj.weight"][0](*silu_mul_quant_groups(rows, torch_chain=True)).view(x.shape)

    @property
    def bytes(self):
        return super().bytes + sum(part.bytes for parts in self.packed.values() for part in parts)

    @property
    def feature_width(self) -> int:
        return self.packed["fc.weight"][0].in_features // len(self.features)
