# SPDX-License-Identifier: Apache-2.0
"""Muse Glimmer's gated attention: sliding-window layers with RoPE, full layers without positions.

Every row reads its keys from the pages it was written to, in prefill as in decode: the model was trained with its full
layers' K/V rounded to NVFP4, the query's own token included.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from hibana.kernels.attention_plan import AttentionGeometry, AttentionPlanner, host_indptr
from hibana.kernels.inkling_attention import attention as window_attention
from hibana.kernels.muse import gated
from hibana.kernels.qk_norm_rope import norm_rope
from hibana.model.bolt.linear import PackedLinear
from hibana.model.muse import config as c

Q = c.NUM_ATTENTION_HEADS * c.HEAD_DIM
KV = c.NUM_KV_HEADS * c.HEAD_DIM
SCALE = c.QK_SCALE * c.HEAD_DIM ** -0.5
WINDOW_STEPS = 4  # rows of a sequence one program of the window kernel takes: 64 packed rows of 16 query heads


@dataclass
class Layout:
    """Where a forward's rows find their K/V. `full` and `local` are planned FlashInfer wrappers (a prefill's both; in
    decode and verification the engine's for the full layers), `index` the window kernel's page lists."""
    full: object = None
    local: object = None
    index: tuple[torch.Tensor, torch.Tensor] | None = None
    row_len: torch.Tensor | None = None
    steps: int = 1
    pages: torch.Tensor | None = None
    window_pages: torch.Tensor | None = None


class PrefillPlans:
    """A prefill's two FlashInfer plans: each sequence's rows against all of its pages, and against its window's."""

    def __init__(self, device: torch.device):
        import flashinfer
        self.space = [torch.empty(256 * 2**20, dtype=torch.uint8, device=device) for _ in range(2)]
        self.full, self.local = (flashinfer.BatchPrefillWithPagedKVCacheWrapper(ws, "NHD") for ws in self.space)

    def plan(self, kv_pool, counts: list[int], pages: list[torch.Tensor]) -> Layout:
        """`counts` new rows a sequence, at the end of its `pages`."""
        geometry = dict(q_heads=c.NUM_ATTENTION_HEADS, kv_heads=c.NUM_KV_HEADS, head_dim=c.HEAD_DIM, score_scale=c.QK_SCALE)
        sliding = kv_pool.sliding
        near = [sliding.map_pages(p[max(0, p.shape[0] - n - c.SLIDING_WINDOW + 1):]) for n, p in zip(counts, pages)]
        rows, ones = host_indptr(counts), torch.ones(len(counts), dtype=torch.int32)
        for wrapper, lists, dtype, window in ((self.full, pages, kv_pool.dtype, None),
                                              (self.local, near, sliding.dtype, c.SLIDING_WINDOW - 1)):
            planner = AttentionPlanner(AttentionGeometry(**geometry, kv_dtype=dtype, window_left=window))
            planner.paged_prefill(wrapper, rows, host_indptr([p.shape[0] for p in lists]), torch.cat(lists), ones, causal=True)
        own = torch.cat([p[p.shape[0] - n:] for n, p in zip(counts, pages)])
        return Layout(self.full, self.local, pages=own, window_pages=sliding.map_pages(own))


def reference(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, window: int | None) -> torch.Tensor:
    """One sequence's attention over its own rows in FP32 PyTorch (a forward without pools, and the tests' reference)."""
    t, group = q.shape[0], q.shape[1] // k.shape[1]
    k, v = (x.float().repeat_interleave(group, 1).transpose(0, 1) for x in (k, v))
    scores = q.float().transpose(0, 1) @ k.transpose(1, 2) * SCALE
    behind = torch.arange(t, device=q.device)[:, None] - torch.arange(t, device=q.device)[None]
    hidden = behind < 0 if window is None else (behind < 0) | (behind >= window)
    out = torch.softmax(scores.masked_fill(hidden, float("-inf")), -1) @ v
    return out.transpose(0, 1).to(q.dtype)


class Attention:
    tap = None  # the forward's feature dict while this layer's queries are requested (FeatureRequest.queries)
    signal = None  # called (inside the graph too) once a verification forward has this layer's queries and K/V

    def __init__(self, w, prefix: str, index: int, device: torch.device, cos_sin: torch.Tensor):
        self.index, self.local = index, index in c.LOCAL_LAYERS
        # one product: the checkpoint's four projections share their tensor scale
        self.qkvg = PackedLinear.fused(w, [f"{prefix}.{name}_proj" for name in ("q", "k", "v", "gate")], device)
        self.o = PackedLinear.load(w, [f"{prefix}.o_proj"], device)
        self.cos_sin = cos_sin  # a full layer's: one row, the identity rotation
        self.unit = torch.zeros(c.HEAD_DIM, dtype=torch.bfloat16, device=device)  # the QK norms have no weight

    def forward(self, x: torch.Tensor, positions: torch.Tensor, layout: Layout | None, kv_pool) -> torch.Tensor:
        t = x.shape[0]
        p = self.qkvg(x)
        at = positions if self.local else torch.zeros_like(positions)
        heads = lambda first, n: p[:, first:first + n * c.HEAD_DIM].view(t, n, c.HEAD_DIM)  # noqa: E731
        q = norm_rope(heads(0, c.NUM_ATTENTION_HEADS), at, self.cos_sin, self.unit, c.HEAD_DIM, c.RMS_NORM_EPS)
        k = norm_rope(heads(Q, c.NUM_KV_HEADS), at, self.cos_sin, self.unit, c.HEAD_DIM, c.RMS_NORM_EPS)
        v = heads(Q + KV, c.NUM_KV_HEADS).contiguous()
        gate = p[:, Q + 2 * KV:]
        if layout is None:
            return self.o(gated(reference(q, k, v, c.SLIDING_WINDOW if self.local else None).reshape(t, Q), gate))
        if self.local:
            pool = kv_pool.sliding
            pool.write(self.index, layout.window_pages, k, v)
            if layout.local is None:
                return self.o(self._window(q, pool.cache(self.index), layout, p))
            attn = layout.local.run(q, pool.cache(self.index))
        else:
            kv_pool.write(self.index, layout.pages, k, v)
            if self.tap is not None:
                (features, verify), self.tap = self.tap, None
                features["queries"] = q.reshape(t, Q)
                if verify and self.signal is not None:
                    self.signal()
            attn = layout.full.run(q, kv_pool.cache(self.index), kv_cache_sf=kv_pool.scales(self.index))
        return self.o(gated(attn.reshape(t, Q), gate))

    def _window(self, q: torch.Tensor, caches, layout: Layout, p: torch.Tensor) -> torch.Tensor:
        """Decode and verification over the window, gated in the kernel. A sequence's rows go WINDOW_STEPS to a program
        (the largest share that divides them): its 2,048 keys are read again for each share, 2 MB a layer against the
        layer's 290 MB of weights."""
        indptr, indices = layout.index
        share = next(n for n in range(WINDOW_STEPS, 0, -1) if layout.steps % n == 0)
        starts = indptr[:-1].repeat_interleave(layout.steps // share)
        none = torch.full(q.shape[:2], float("-inf"), dtype=torch.float32, device=q.device)  # no sink
        return window_attention(q, None, None, none, caches, starts, indices, layout.row_len, c.SLIDING_WINDOW, SCALE, p, Q + 2 * KV,
                                share).reshape(q.shape[0], Q)
