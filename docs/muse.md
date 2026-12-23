# Muse Glimmer 1.5 30B

`hibana serve muse` serves the text model of `meta-models/Muse-Glimmer-1.5-30B-NVFP4` on one Spark, on port 30010.
`muse-glimmer` is an alias. The checkpoint and its drafter are pinned in `hibana/model/muse/config.py` and downloaded by
the normal launcher.

```bash
hibana serve muse
hibana serve muse --throughput      # up to 16 requests together
hibana chat muse
```

It serves text only (the checkpoint's vision tower is not loaded) and drafts with Meta's DFlash2 draft. Every profile
serves the checkpoint's own weights and verifies every draft exactly; `exact` and `fast` decode up to 4 requests
together, `throughput` up to 16. There are no 3-bit copies, the SSD tier is off in every profile, and constrained
output is rejected ([API](api.md#constrained-output)).

## The model

A dense decoder of 52 layers: three sliding-window layers with RoPE, then one layer that attends everything and has no
positions, thirteen times. Hidden size 6,656, SwiGLU width 19,968, 32 query and 2 KV heads of 128, window 2,048.

- **Norms.** Each sublayer is normalized before and after; the stored weights are offsets from 1, except the final
  norm's. The embedding, the queries and the keys pass an RMS norm without weights.
- **Attention.** The scores are scaled by 3.87 / sqrt(128), and a sigmoid gate multiplies the output.
- **Logits** are multiplied by 0.196 and softcapped at 20.
- **Formats.** Meta trained the checkpoint for its formats: the FFN is NVFP4 in weights and activations; the attention
  projections, the embedding and the head are NVFP4 weights under BF16 activations; the full layers' K/V is NVFP4 and the
  window layers' BF16. A decode token reads 14.9 GB of weights.

## Package

| File | Contents |
|---|---|
| `config.py` | The pinned checkpoint and drafter, the geometry |
| `model.py` | Loading, the layer, the engine contract |
| `linear.py` | The weight-only NVFP4 projections |
| `attention.py` | The fused query, key, value and gate projection; attention in prefill and decode; an FP32 reference |
| `draft.py` | The DFlash2 draft on its packed NVFP4 weights |
| `kernels/muse.py` | The joined post- and pre-norms with the residual, and the output gate |
| `api/parsers/muse.py` | The reply parser |

## State

There is no recurrent state (`HIBANA_VERIFY_STATE=snapshots`). The 13 full layers keep every token's K/V in the KV
pool, as NVFP4 (3,744 bytes a token). The 39 window layers keep theirs in the sliding pool (`cache/sliding_pool.py`), in
BF16 whatever `HIBANA_KV_FORMAT` says (`Target.window_kv_bf16`): a running request holds its last window there, a cached
prefix's snapshot the window before it. `HIBANA_KV_FORMAT=fp8` is accepted but unmeasured; `sim-bf16` is for parity.

## Arithmetic

- **Weight-only products** (attention projections, head, the draft) run on FlashInfer's CuTe DSL BF16 x NVFP4 GEMM. Its
  tiles give the same bits, so `model/muse/linear.py` picks the fastest for the row count: 16 x 64 up to 16 rows, 32 x 64
  up to 64, 64 x 128 beyond. Prefill splits a chunk's products into pieces of at most 1,024 rows, 512 for the draft's
  input projection (`PRODUCT_ROWS`): whole, their activations fall out of the L2 cache and take 1.6 to 1.9 times as long.
- **FFN products** of up to 128 rows take a 64 x 64 tile, bit-identical to the default one; prefill uses the fused
  gate/up kernel (`kernels/mlp_fusion.py`) and a swept tactic for the down projection.
- **Attention** runs on FlashInfer's paged kernels in prefill and in decode's full layers, and on Inkling's window
  kernel in decode's window layers.

Against vLLM on 15,142 prompt tokens of code and documentation (log-probability of each token, and how often the two
agree on the likeliest one):

| Pair | Mean absolute difference | Mean difference | Same top token |
|---|---|---|---|
| Hibana and vLLM, both BF16 K/V | 0.145 | +0.002 ± 0.002 | 93.1% |
| Hibana and itself, embeddings perturbed by 2^-8 | 0.143 | -0.003 | 93.3% |
| Hibana, NVFP4 and BF16 K/V | 0.160 | +0.007 ± 0.002 | 92.6% |

So the two engines differ by as much as rounding noise at the input moves one of them. The model amplifies such noise;
no task evaluation has been run on this target.

## The draft

Meta's draft has five sliding-window layers and a block of 16: the pending token and 15 drafts. It reads the target's
embeddings before their norm and the outputs of the target layers it names, and its logits take neither the multiplier
nor the softcap. `throughput` verifies 7 drafts from 8 requests on (`HIBANA_SPEC_DEPTHS=8:7,16:7`): past about 128 rows
the products are bound by compute, so a deep tail costs more than it returns.

[Adaptive verification](operations.md#adaptive-verification-dflash2) (`HIBANA_SPEC_POLICY=budget`) is available and off:
up to 128 rows a verified row costs about 0.2 ms of an 80 to 90 ms forward, so verifying fewer saves little. In
`throughput`, total tokens/s, one run each (greedy / T = 1):

| Verification | 8 requests | 16 requests |
|---|---|---|
| Fixed, 7 drafts (the default) | 234.3 / 226.6 | 387.9 / 370.9 |
| Adaptive, up to 7 | 226.5 / 222.2 | 391.4 / 358.6 |
| Adaptive, up to 11 | 228.1 / 214.6 | 372.9 / 344.7 |

Past its 2,048-token window the draft reads the pages the target attends to most (HiDraft,
[operations](operations.md#settings)), ranked by the queries and keys of layer 27, the middle full layer. Its pages go to
`draft-pages/` under this target's SSD directory although the SSD tier is off. `HIBANA_HIDRAFT=0` keeps the window.
Greedy, up to 1,024 tokens a reply; tokens/s is a request's mean while it decodes, total counts the prefills too:

| Prompts | Requests | Tokens a round, window -> pages | Tokens/s, window -> pages | Total tokens/s |
|---|---|---|---|---|
| RULER v2, 8K | 1 | 4.1 -> 8.6 | 56.6 -> 93.5 | 37.1 -> 64.5 |
| RULER v2, 32K | 1 | 4.0 -> 6.4 | 51.1 -> 77.6 | 18.1 -> 21.3 |
| RULER v2, 64K | 1 | 4.0 -> 6.6 | 50.6 -> 75.0 | 10.2 -> 12.0 |
| Python source, 30K | 1 | 4.0 -> 4.9 | 45.4 -> 55.4 | 31.3 -> 35.7 |
| RULER v2, 8K | 4 | 4.6 -> 8.2 | 32.9 -> 45.3 | 81.8 -> 102.4 |
| RULER v2, 32K | 4 | 4.3 -> 7.4 | 14.5 -> 21.1 | 24.8 -> 25.1 |
| RULER v2, 64K | 4 | 3.7 -> 6.3 | 7.6 -> 12.7 | 10.9 -> 10.8 |
| Python source, 30K | 4 | 4.0 -> 5.0 | 25.2 -> 31.0 | 57.5 -> 61.1 |

RULER's answers copy from the prompt, which suits the pages. With four long prompts the prefills take most of the time,
so the total hardly moves.

## Chat format

A reply is a sequence of messages, each to a recipient: those to itself are the reasoning, those to the user the
content, those to a tool the calls. The efforts are `low`, `medium`, `high` and `xhigh` (the default); `none` and
`minimal` ask for `low`, since the template cannot turn thinking off.

## Speed

One GB10, 512-token replies to short prompts at low effort, total tokens/s, one run each. vLLM served the same
checkpoint and draft, at the better of its 7 and 15 drafts and of its BF16 and NVFP4 K/V for each cell, with its
weight-only products on b12x (the kernels it picks by default did not load on the tested driver).

| Requests | Hibana greedy | vLLM greedy | Hibana T = 1 | vLLM T = 1 |
|---|---|---|---|---|
| 1 | 41.3 | 34.7 | 40.3 | 32.0 |
| 4 | 132.0 | 112.4 | 127.7 | 104.4 |
| 8 | 232.9 | 199.6 | 223.3 | 175.2 |
| 16 | 391.9 | 329.4 | 371.5 | 289.2 |

A cold prompt with the draft on prefills at about 2,800 to 3,100 tokens/s at 6.8K tokens and 2,790 at 27K (vLLM: 2,130 and
2,040).
