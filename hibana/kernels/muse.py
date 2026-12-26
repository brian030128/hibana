# SPDX-License-Identifier: Apache-2.0
"""Muse Glimmer's steps between its projections: the sandwich norms with their residual, and the attention output gate."""

from __future__ import annotations

import functools
from pathlib import Path

import torch
import triton
import triton.language as tl

from hibana.kernels.builds import load_cuda_extension
from hibana.kernels.flashnext_fused import _silu_torch
from hibana.kernels.nvfp4_quant import _scale_buffer, e2m1_pairs, rcp_approx_ftz

ATTENTION_ROWS = 8  # rows a block of csrc/muse_attn.cu


@functools.cache
def _attention_module():
    return load_cuda_extension("hibana_muse_attn", Path(__file__).resolve().parent / "csrc" / "muse_attn.cu")


def attention_blocks(counts: list[int], lengths: list[int]) -> list[tuple[int, int, int, int]]:
    """`chunk_attention`'s blocks for sequences of `counts` new rows at the end of `lengths` keys."""
    blocks, row, key = [], 0, 0
    for n, length in zip(counts, lengths):
        blocks += [(row + r, key, length - n + r + 1, min(ATTENTION_ROWS, n - r)) for r in range(0, n, ATTENTION_ROWS)]
        row, key = row + n, key + length
    return blocks


def chunk_attention(q: torch.Tensor, cache: tuple[torch.Tensor, torch.Tensor], pages: torch.Tensor, blocks: torch.Tensor,
                    scale: float) -> torch.Tensor:
    """A prefill chunk's rows q BF16 [T, 32, 128] against their sequences' keys up to their own, in FP8 pages of one token
    (csrc/muse_attn.cu); queries and keys of unit RMS, which meet in E4M3, as the weights do."""
    out = torch.empty_like(q)
    _attention_module().attention(q, *cache, pages, blocks, out, scale)
    return out


@triton.jit
def _store_row(x, first, row, Out, Scales, Gain, W: tl.constexpr, BLOCK: tl.constexpr, FORM: tl.constexpr):
    """x [BLOCK], columns `first`.. of a row of W, as FORM: BF16, or the bytes of `mxfp8.quantize_prefill` or
    `nvfp4_quant.nvfp4_quantize` on that BF16 row."""
    at = first + tl.arange(0, BLOCK)
    x = x.to(tl.bfloat16)
    if FORM == "bf16":
        tl.store(Out + row * W + at, x, mask=at < W)
    else:
        SIZE: tl.constexpr = 32 if FORM == "mxfp8" else 16
        groups = tl.reshape(x.to(tl.float32), (BLOCK // SIZE, SIZE))
        top = tl.max(tl.abs(groups), 1)
        if FORM == "mxfp8":
            raw = top * (1.0 / 448.0)
            bits = raw.to(tl.int32, bitcast=True)
            exponent = tl.where(raw == 0.0, 0, tl.minimum(((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(tl.int32), 254))
            inverse = tl.where(exponent == 0, 0.0, ((254 - exponent) << 23).to(tl.float32, bitcast=True))
            codes = (groups * inverse[:, None]).to(tl.float8e4nv, fp_downcast_rounding="rtne")
            tl.store(Out + row * W + at, tl.reshape(codes, (BLOCK,)), mask=at < W)
            factor = exponent.to(tl.uint8)
        else:
            gain = tl.load(Gain)
            factor = (gain * (top * rcp_approx_ftz(tl.full((), 6.0, tl.float32)))).to(tl.float8e4nv)
            inverse = tl.where(top != 0.0, rcp_approx_ftz(factor.to(tl.float32) * rcp_approx_ftz(gain)), 0.0)
            pairs = first // 2 + tl.arange(0, BLOCK // 2)
            tl.store(Out + row * (W // 2) + pairs, e2m1_pairs(tl.reshape(groups * inverse[:, None], (BLOCK,)), BLOCK), mask=pairs < W // 2)
        c = first // SIZE + tl.arange(0, BLOCK // SIZE)
        swizzled = row // 128 * (128 * (W // SIZE)) + row % 32 * 16 + row % 128 // 32 * 4 + c // 4 * 512 + c % 4
        tl.store(Scales + swizzled, factor, mask=c < W // SIZE)


def _outputs(like: torch.Tensor, width: int, into) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, str]:
    """(values, scales, gain, form) for `_store_row`: `into` None for BF16, "mxfp8", the global scale of an NVFP4 product, or
    "" for nothing."""
    rows, device = like.shape[0], like.device
    if into is None:
        return torch.empty((rows, width), dtype=torch.bfloat16, device=device), None, None, "bf16"
    if isinstance(into, str) and not into:
        return None, None, None, ""
    if isinstance(into, str):
        shape, whole = (-(-rows // 128) * 128 * (width // 32),), rows % 128 == 0  # the padding rows' scales are zeros
        scales = torch.empty(shape, dtype=torch.uint8, device=device) if whole else torch.zeros(shape, dtype=torch.uint8, device=device)
        return torch.empty((rows, width), dtype=torch.float8_e4m3fn, device=device), scales, None, "mxfp8"
    return torch.empty((rows, width // 2), dtype=torch.uint8, device=device), _scale_buffer(rows, width, device), into, "nvfp4"


def _result(out, scales, form):
    return out if form == "bf16" else (out, scales.view(torch.float8_e8m0fnu) if form == "mxfp8" else scales)


@triton.jit
def _sandwich_kernel(Y, R, Post, Next, Out, Scales, Gain, Out2, Scales2, post_eps, next_eps, stride_y, stride_r, W: tl.constexpr, BLOCK: tl.constexpr,
                     ADD: tl.constexpr, FORM: tl.constexpr, FORM2: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    r_at = R + row * stride_r
    if ADD:
        y_at = Y + row * stride_y
        total = 0.0
        for i in tl.static_range(0, W, BLOCK):
            at = i + tl.arange(0, BLOCK)
            y = tl.load(y_at + at, mask=at < W, other=0.0).to(tl.float32)
            total += tl.sum(y * y)
        scale = tl.rsqrt(total / W + post_eps)
    total = 0.0
    for i in tl.static_range(0, W, BLOCK):
        at = i + tl.arange(0, BLOCK)
        live = at < W
        r = tl.load(r_at + at, mask=live, other=0.0)
        if ADD:
            y = tl.load(y_at + at, mask=live, other=0.0).to(tl.float32) * scale * tl.load(Post + at, mask=live, other=0.0)
            r = (r.to(tl.float32) + y.to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
            tl.store(r_at + at, r, mask=live)
        r = r.to(tl.float32)
        total += tl.sum(r * r)
    scale = tl.rsqrt(total / W + next_eps)
    for i in tl.static_range(0, W, BLOCK):
        at = i + tl.arange(0, BLOCK)
        live = at < W
        r = tl.load(r_at + at, mask=live, other=0.0).to(tl.float32)
        x = r * scale * tl.load(Next + at, mask=live, other=0.0)
        _store_row(x, i, row, Out, Scales, Gain, W, BLOCK, FORM)
        if FORM2 != "":
            _store_row(x, i, row, Out2, Scales2, Gain, W, BLOCK, FORM2)


def sandwich(y: torch.Tensor | None, residual: torch.Tensor, post: torch.Tensor | None, following: torch.Tensor,
             post_eps: float, eps: float, into=None):
    """residual += BF16(rms(y) * post), in place, then rms(residual) * following: a sublayer's output normalized into
    the stream and the next sublayer's input, BF16 [T, W] with FP32 weights. Without `y`, the input norm alone. `into`: the
    input as the next product reads it, (codes, scales) in MXFP8 ("mxfp8") or NVFP4 (its global scale); a pair of these
    gives both."""
    width, add = residual.shape[1], y is not None
    first, second = into if isinstance(into, tuple) else (into, "")
    (out, scales, gain, form), (out2, scales2, _, form2) = _outputs(residual, width, first), _outputs(residual, width, second)
    _sandwich_kernel[(residual.shape[0],)](y if add else residual, residual, post if add else following, following, out, scales, gain, out2, scales2,
                                           post_eps, eps, y.stride(0) if add else 0, residual.stride(0), W=width, BLOCK=2048, ADD=add,
                                           FORM=form, FORM2=form2, num_warps=8)
    result = _result(out, scales, form)
    return (result, _result(out2, scales2, form2)) if form2 else result


@triton.jit
def _gate_kernel(X, Gate, Out, Scales, stride_g, N: tl.constexpr, BLOCK: tl.constexpr, FORM: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    first = tl.program_id(1) * BLOCK
    at = first + tl.arange(0, BLOCK)
    x = tl.load(X + row * N + at).to(tl.float32)
    g = tl.load(Gate + row * stride_g + at).to(tl.float32)
    _store_row(x / (1.0 + tl.exp(-g)), first, row, Out, Scales, Out, N, BLOCK, FORM)


@triton.jit
def _transcode_kernel(Planes, Scales, RowScale, Levels, Magnitudes, Codes, Out, OutScales, gain, CHUNKS, WAYS: tl.constexpr, BLOCK: tl.constexpr):
    n, first = tl.program_id(0).to(tl.int64), tl.program_id(1) * BLOCK
    COUNT: tl.constexpr = BLOCK // 128
    GROUPS: tl.constexpr = BLOCK // 16
    lane, tile, block = n % 8, n % 32 // 8, n // 32
    chunk = first // 128 + tl.arange(0, COUNT)
    # `kernels.w3.codes` of the row: bit b of column 128 chunk + 16 s + 4 t + j
    s, t, j = tl.arange(0, 8), tl.arange(0, 4), tl.arange(0, 4)
    q = tl.zeros((COUNT, 8, 4, 4), tl.int32)
    for b in tl.static_range(3):
        part = tile * 3 + b
        at = (block * CHUNKS + chunk[:, None]) * 384 + part // 4 * 128 + (lane * 4 + t[None, :]) * 4 + part % 4
        word = tl.load(Planes + at, mask=chunk[:, None] < CHUNKS, other=0)
        shift = (4 * j[None, :] + b + 16 * (s[:, None] // 4) + s[:, None] % 4) % 32
        q |= ((word[:, None, :, None] >> shift[None, :, None, :]) & 1) << b
    q = tl.reshape(q, (GROUPS, 16))
    size = tl.where(q >= 4, q - 4, 3 - q)
    group = first // 16 + tl.arange(0, GROUPS)
    live = group < CHUNKS * 8
    at = (block * CHUNKS + group // 8) * 128 + lane // 2 * 32 + tile * 8 + group % 8 // 2 * 2 + lane % 2
    scale = tl.load(Scales + at, mask=live, other=1.0).to(tl.float32) * tl.load(RowScale + n) / gain
    best, factor, code = tl.full((GROUPS,), float("inf"), tl.float32), tl.zeros((GROUPS,), tl.float8e4nv), tl.zeros((GROUPS, 16), tl.int32)
    for way in tl.static_range(WAYS):
        cross, square, mapped = tl.zeros((GROUPS,), tl.float32), tl.zeros((GROUPS,), tl.float32), tl.zeros((GROUPS, 16), tl.int32)
        for i in tl.static_range(4):
            m, mine = tl.load(Magnitudes + way * 4 + i), size == i
            many = tl.sum(mine.to(tl.int32), 1).to(tl.float32)
            cross += many * m * tl.load(Levels + i)
            square += many * m * m
            mapped = tl.where(mine, tl.load(Codes + way * 4 + i), mapped)
        tried = tl.minimum(tl.maximum(scale * cross / square, 2.0**-9), 448.0).to(tl.float8e4nv)
        real = tried.to(tl.float32) / scale
        error = real * (real * square - 2.0 * cross)
        better = error < best
        best, factor, code = tl.where(better, error, best), tl.where(better, tried, factor), tl.where(better[:, None], mapped, code)
    lo, hi = tl.split(tl.reshape(code | (q < 4).to(tl.int32) << 3, (BLOCK // 2, 2)))
    pair = first // 2 + tl.arange(0, BLOCK // 2)
    tl.store(Out + n * CHUNKS * 64 + pair, (lo | hi << 4).to(tl.uint8), mask=pair < CHUNKS * 64)
    tl.store(OutScales + n * CHUNKS * 8 + group, factor, mask=live)


def transcode(weight, gain: float, codes: list[list[int]], magnitudes: list[list[float]]) -> tuple[torch.Tensor, torch.Tensor]:
    """A 3-bit matrix (`kernels.w3.W3Weight` with levels of both signs alike) as E2M1 codes [N, K / 2] and E4M3 scales
    [N, K / 16] in units of `gain`: each group of 16 takes the way to map the four |levels| onto E2M1's (its `codes` and
    `magnitudes`, [ways, 4]) and the scale with the least squared error."""
    n, k, device = weight.out_features, weight.in_features, weight.planes.device
    out = torch.empty((n, k // 2), dtype=torch.uint8, device=device)
    scales = torch.empty((n, k // 16), dtype=torch.float8_e4m3fn, device=device)
    table = lambda x, dtype: torch.tensor(x, dtype=dtype, device=device)  # noqa: E731
    _transcode_kernel[(n, triton.cdiv(k, 2048))](
        weight.planes.view(torch.int32), weight.scales.view(torch.float8_e4m3fn), weight.row_scale, table(weight.codebook[4:], torch.float32),
        table(magnitudes, torch.float32), table(codes, torch.int32), out, scales, gain, k // 128, WAYS=len(codes), BLOCK=2048, num_warps=8)
    return out, scales


def gated(x: torch.Tensor, gate: torch.Tensor, into: str | None = None):
    """BF16(x * sigmoid(gate)), or that in MXFP8 (`into`, as `sandwich`'s): x [T, N] contiguous, gate [T, N] of any row
    stride; N a multiple of 1,024."""
    rows, n = x.shape
    out, scales, _, form = _outputs(x, n, into)
    _gate_kernel[(rows, n // 1024)](x, gate, out, scales, gate.stride(0), N=n, BLOCK=1024, FORM=form, num_warps=4)
    return _result(out, scales, form)


@triton.jit
def _silu_mul_kernel(Gate, Up, Out, stride_g, stride_u, N: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    at = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    live = at < N
    g = tl.load(Gate + row * stride_g + at, live, 0.0).to(tl.float32)
    u = tl.load(Up + row * stride_u + at, live, 0.0).to(tl.float32)
    tl.store(Out + row * N + at, (_silu_torch(g).to(tl.bfloat16).to(tl.float32) * u).to(tl.bfloat16), live)


def silu_mul(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """BF16(BF16(silu(gate)) * up), the bits of `ops.silu_and_mul`: [T, N] each, of any row stride."""
    rows, n = gate.shape
    out = torch.empty((rows, n), dtype=torch.bfloat16, device=gate.device)
    _silu_mul_kernel[(rows, triton.cdiv(n, 2048))](gate, up, out, gate.stride(0), up.stride(0), N=n, BLOCK=2048, num_warps=4)
    return out


@triton.jit
def _norm_rope_store_kernel(K, V, Pos, CosSin, Pages, Kout, Vout, stride_t, eps, H: tl.constexpr, D: tl.constexpr):
    t, h = tl.program_id(0), tl.program_id(1)
    base, half = t * stride_t + h * D, tl.arange(0, D // 2)
    x = tl.load(K + base + tl.arange(0, D)).to(tl.float32)
    scale = tl.rsqrt(tl.sum(x * x, axis=0) / D + eps)
    a = (tl.load(K + base + half).to(tl.float32) * scale).to(tl.bfloat16).to(tl.float32)
    b = (tl.load(K + base + D // 2 + half).to(tl.float32) * scale).to(tl.bfloat16).to(tl.float32)
    turn = CosSin + tl.load(Pos + t) * D + half
    cos, sin = tl.load(turn), tl.load(turn + D // 2)
    out = (tl.load(Pages + t).to(tl.int64) * H + h) * D
    tl.store(Kout + out + half, (a * cos - b * sin).to(tl.bfloat16).to(tl.float32).to(Kout.dtype.element_ty))
    tl.store(Kout + out + D // 2 + half, (b * cos + a * sin).to(tl.bfloat16).to(tl.float32).to(Kout.dtype.element_ty))
    cols = tl.arange(0, D)
    tl.store(Vout + out + cols, tl.load(V + base + cols).to(tl.float32).to(Vout.dtype.element_ty))


def norm_rope_store(k: torch.Tensor, v: torch.Tensor, positions: torch.Tensor, cos_sin: torch.Tensor,
                    caches: tuple[torch.Tensor, torch.Tensor], pages: torch.Tensor, eps: float) -> None:
    """`norm_rope` (unit weight, every dimension rotated) of the keys and the values as they are, BF16 [T, H, D] views of one
    row stride, into an FP8 or BF16 pool's rows `pages`: the bits of `KvPool.write`, one launch for its eight (52 layers of
    16 rows: 0.6 ms)."""
    t, h, d = k.shape
    _norm_rope_store_kernel[(t, h)](k, v, positions, cos_sin, pages, *caches, k.stride(0), eps, H=h, D=d, num_warps=4)


@triton.jit
def _row_dots_kernel(X, Weight, Rows, Out, stride_x, R, K: tl.constexpr, BLOCK: tl.constexpr):
    row, i = tl.program_id(0).to(tl.int64), tl.program_id(1)
    x_at, w_at = X + row * stride_x, Weight + tl.load(Rows + row * R + i) * K
    total = tl.zeros((BLOCK,), tl.float32)
    for start in tl.static_range(0, K, BLOCK):
        at = start + tl.arange(0, BLOCK)
        total += tl.load(x_at + at, at < K, 0.0).to(tl.float32) * tl.load(w_at + at, at < K, 0.0).to(tl.float32)
    tl.store(Out + row * R + i, tl.sum(total, 0).to(tl.bfloat16))


def row_dots(x: torch.Tensor, weight: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """BF16(x[i] . weight[rows[i, j]]) summed in FP32: x BF16 [M, K], weight BF16 [N, K], rows int64 [M, R] -> [M, R]."""
    rows = rows.contiguous()
    out = torch.empty(rows.shape, dtype=torch.bfloat16, device=x.device)
    _row_dots_kernel[tuple(rows.shape)](x, weight, rows, out, x.stride(0), rows.shape[1], K=weight.shape[1], BLOCK=512, num_warps=4)
    return out
