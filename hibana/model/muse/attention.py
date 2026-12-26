# SPDX-License-Identifier: Apache-2.0
"""Muse Glimmer's gated attention: sliding-window layers with RoPE, full layers without positions.

Every row reads its keys from the pages it was written to, in prefill as in decode: the model was trained with its full
layers' K/V rounded to NVFP4, the query's own token included.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import accumulate

import torch

from hibana.engine.config import current
from hibana.engine.upload import upload
from hibana.kernels.attention_plan import AttentionGeometry, AttentionPlanner, host_indptr
from hibana.kernels.inkling_attention import attention as window_attention
from hibana.kernels.muse import attention_blocks, chunk_attention, gated, norm_rope_store
from hibana.kernels.qk_norm_rope import norm_rope
from hibana.model.muse import config as c
from hibana.model.muse import mixed, prefill
from hibana.model.muse.linear import PackedLinear

Q = c.NUM_ATTENTION_HEADS * c.HEAD_DIM
KV = c.NUM_KV_HEADS * c.HEAD_DIM
SCALE = c.QK_SCALE * c.HEAD_DIM ** -0.5
WINDOW_STEPS = 4  # rows of a sequence one program of the window kernel takes: 64 packed rows of 16 query heads


class PackedRows:
    """Packed sequences of their own lengths as the window kernel takes them: programs of WINDOW_STEPS rows, a sequence's
    last one filled up with copies of its last row. The rows and sequences fix the number of programs, so a CUDA graph
    holds any split of them; the programs a split leaves over repeat the last sequence's last row."""

    def __init__(self, offsets: torch.Tensor, seq: torch.Tensor, pos: torch.Tensor, kv_indptr: torch.Tensor):
        """offsets [B + 1]: each sequence's rows; seq, pos [R]: each row's sequence and place in it; kv_indptr [B + 1]:
        each sequence's keys, its own rows' last."""
        lengths = offsets.diff()
        ends = ((lengths + WINDOW_STEPS - 1) // WINDOW_STEPS).cumsum(0)  # each sequence's programs, up to and including it
        starts = torch.nn.functional.pad(ends[:-1], (1, 0))
        programs = (seq.shape[0] + (WINDOW_STEPS - 1) * lengths.shape[0]) // WINDOW_STEPS
        program = torch.arange(programs, device=seq.device)
        owner = torch.searchsorted(ends, program, right=True).clamp(max=lengths.shape[0] - 1)
        place = ((program - starts[owner])[:, None] * WINDOW_STEPS + torch.arange(WINDOW_STEPS, device=seq.device)).view(-1)
        owner = owner.repeat_interleave(WINDOW_STEPS, output_size=programs * WINDOW_STEPS)
        self.rows = offsets[owner] + torch.minimum(place, lengths[owner] - 1)  # the packed row in each program's place
        self.cells = starts[seq] * WINDOW_STEPS + pos  # where each packed row's output lands
        self.row_len = (kv_indptr.diff() - lengths)[seq] + pos + 1  # the keys each row sees
        self.ends = torch.stack((self.row_len[offsets[:-1]], self.row_len[offsets[1:] - 1]), 1).view(-1)  # first, last row's
        self.program_starts, self.program_len = kv_indptr[owner[::WINDOW_STEPS]], self.row_len[self.rows]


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
    packed: PackedRows | None = None  # a verification of sequences of their own lengths


@dataclass
class ChunkPlan:
    """`kernels.muse.chunk_attention` for one chunk, called as a planned FlashInfer wrapper is."""
    pages: torch.Tensor
    blocks: torch.Tensor
    ends: torch.Tensor  # the sequences' last rows
    end_blocks: torch.Tensor  # for the queries of those rows alone

    def run(self, q: torch.Tensor, cache, kv_cache_sf=None) -> torch.Tensor:
        return chunk_attention(q, cache, self.pages, self.blocks if len(q) > len(self.ends) else self.end_blocks, SCALE)


class PrefillPlans:
    """A prefill's two plans: each sequence's rows against all of its pages, and against its window's. FlashInfer's, but a
    `ChunkPlan` for a chunk's full layers over an FP8 pool with `HIBANA_MUSE_PREFILL`. The window layers keep theirs: the
    chunk kernel saves them 7 ms of a 470 ms chunk, for KL 0.061 to the exact prefill instead of 0.055."""

    def __init__(self, device: torch.device):
        import flashinfer
        self.space = [torch.empty(256 * 2**20, dtype=torch.uint8, device=device) for _ in range(2)]
        self.full, self.local = (flashinfer.BatchPrefillWithPagedKVCacheWrapper(ws, "NHD") for ws in self.space)

    def plan(self, kv_pool, counts: list[int], pages: list[torch.Tensor]) -> Layout:
        """`counts` new rows a sequence, at the end of its `pages`."""
        geometry = dict(q_heads=c.NUM_ATTENTION_HEADS, kv_heads=c.NUM_KV_HEADS, head_dim=c.HEAD_DIM, score_scale=c.QK_SCALE)
        sliding = kv_pool.sliding
        near = [sliding.map_pages(p[max(0, p.shape[0] - n - c.SLIDING_WINDOW + 1):]) for n, p in zip(counts, pages)]
        chunk, layout = current().muse_prefill != "exact" and sum(counts) > prefill.MIN_ROWS, Layout()
        for name, lists, dtype, window in (("full", pages, kv_pool.dtype, None), ("local", near, sliding.dtype, c.SLIDING_WINDOW)):
            lengths, indices = [p.shape[0] for p in lists], torch.cat(lists)
            if chunk and window is None and dtype == torch.float8_e4m3fn:
                blocks = upload(attention_blocks(counts, lengths) + attention_blocks([1] * len(counts), lengths), torch.int32, indices.device)
                ends = upload([end - 1 for end in accumulate(counts)], torch.int64, indices.device)
                layout.full = ChunkPlan(indices.to(torch.int32), blocks[:-len(counts)], ends, blocks[-len(counts):])
                continue
            wrapper = getattr(self, name)
            planner = AttentionPlanner(AttentionGeometry(**geometry, kv_dtype=dtype, window_left=window and window - 1))
            planner.paged_prefill(wrapper, host_indptr(counts), host_indptr(lengths), indices, torch.ones(len(counts), dtype=torch.int32), causal=True)
            setattr(layout, name, wrapper)
        own = torch.cat([p[p.shape[0] - n:] for n, p in zip(counts, pages)])
        layout.pages, layout.window_pages = own, sliding.map_pages(own)
        return layout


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
        names = [f"{prefix}.{name}_proj" for name in ("q", "k", "v", "gate")]
        if isinstance(w, mixed.Folder):
            # q and gate side by side, where both are 3-bit one product; the keys and values another
            names = [names[i] for i in (0, 3, 1, 2)]
            self.qkvg = mixed.Stacked([mixed.linear(w, name, device) for name in names])
            self.widths = [Q, Q, KV, KV]
            self.o = mixed.linear(w, f"{prefix}.o_proj", device)
        else:
            self.qkvg = PackedLinear.load(w, names, device)
            self.widths = [Q, KV, KV, Q]
            self.o = PackedLinear.load(w, [f"{prefix}.o_proj"], device)
        kind = current().muse_prefill
        self.wide = None if kind == "exact" else prefill.WideAttention(w, prefix, device, kind)
        self.into = None if self.wide is None else self.wide.into
        self.cos_sin = cos_sin  # a full layer's: one row, the identity rotation
        self.unit = torch.zeros(c.HEAD_DIM, dtype=torch.bfloat16, device=device)  # the QK norms have no weight

    def forward(self, x, positions: torch.Tensor, layout: Layout | None, kv_pool, rows: torch.Tensor | None = None) -> torch.Tensor:
        """x: BF16, or a prefill chunk's input in the formats `into`. rows: the `ChunkPlan.ends` of a full layer whose other
        rows leave only their keys and values."""
        t, chunk = positions.shape[0], isinstance(x, tuple)
        if chunk:
            (q, gate), (k, v) = (part.chunk(2, 1) for part in self.wide(x))
        else:
            q, *rest = mixed.columns(self.qkvg(x), self.widths)
            (gate, k, v) = rest if self.widths[1] == Q else (rest[2], *rest[:2])
        out = (lambda y: self.wide.o(None, prequantized=gated(y, gate, "mxfp8"))) if chunk else lambda y: self.o(gated(y, gate))
        at = positions if self.local else torch.zeros_like(positions)
        heads = lambda p: p.view(t, -1, c.HEAD_DIM)  # noqa: E731
        q, k, v = norm_rope(heads(q), at, self.cos_sin, self.unit, c.HEAD_DIM, c.RMS_NORM_EPS), heads(k), heads(v)
        if layout is None:
            k = norm_rope(k, at, self.cos_sin, self.unit, c.HEAD_DIM, c.RMS_NORM_EPS)
            return out(reference(q, k, v, c.SLIDING_WINDOW if self.local else None).reshape(t, Q))
        if self.local:
            pool = kv_pool.sliding
            self._store(pool, layout.window_pages, k, v, at)
            if layout.local is None:
                return self.o(self._window(q, pool.cache(self.index), layout, gate))
            attn = layout.local.run(q, pool.cache(self.index), out=torch.empty_like(q))  # its own would be zeroed first: 2.4 ms a chunk
        else:
            self._store(kv_pool, layout.pages, k, v, at)
            if self.tap is not None:
                (features, verify), self.tap = self.tap, None
                features["queries"] = q.reshape(t, Q)
                if verify and self.signal is not None:
                    self.signal()
            if rows is not None:
                q, gate, t = q[rows], gate[rows], len(rows)
                out = lambda y: self.o(gated(y, gate))  # noqa: E731
            attn = layout.full.run(q, kv_pool.cache(self.index), kv_cache_sf=kv_pool.scales(self.index))
        return out(attn.reshape(t, Q))

    def _store(self, pool, pages: torch.Tensor, k: torch.Tensor, v: torch.Tensor, at: torch.Tensor) -> None:
        """The rows' keys, normalized and rotated, and their values into the pool."""
        if pool.rounding is None and not getattr(pool, "nvfp4", False):
            return norm_rope_store(k, v, at, self.cos_sin, pool.cache(self.index), pages, c.RMS_NORM_EPS)
        pool.write(self.index, pages, norm_rope(k, at, self.cos_sin, self.unit, c.HEAD_DIM, c.RMS_NORM_EPS), v.contiguous())

    def _window(self, q: torch.Tensor, caches, layout: Layout, gate: torch.Tensor) -> torch.Tensor:
        """Decode and verification over the window, gated in the kernel. A sequence's rows go WINDOW_STEPS to a program
        (the largest share that divides them): its 2,048 keys are read again for each share, 2 MB a layer against the
        layer's 290 MB of weights."""
        indptr, indices = layout.index
        if layout.packed is not None:
            rows = layout.packed
            return self._scores(q[rows.rows], caches, rows.program_starts, indices, rows.program_len, gate[rows.rows], WINDOW_STEPS)[rows.cells]
        share = next(n for n in range(WINDOW_STEPS, 0, -1) if layout.steps % n == 0)
        starts = indptr[:-1].repeat_interleave(layout.steps // share)
        return self._scores(q, caches, starts, indices, layout.row_len, gate, share)

    @staticmethod
    def _scores(q, caches, starts, indices, row_len, gate, steps) -> torch.Tensor:
        none = torch.full(q.shape[:2], float("-inf"), dtype=torch.float32, device=q.device)  # no sink
        return window_attention(q, None, None, none, caches, starts, indices, row_len, c.SLIDING_WINDOW, SCALE, gate, 0, steps).reshape(q.shape[0], Q)
