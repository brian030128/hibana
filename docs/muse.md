# Muse Glimmer 1.5 30B

`hibana serve muse` serves the text model of `meta-models/Muse-Glimmer-1.5-30B-NVFP4` on one Spark, on port 30012.
`muse-glimmer` is an alias. The checkpoint and its drafter are pinned in `hibana/model/muse/config.py` and downloaded by
the normal launcher.

```bash
hibana serve muse                   # `fast`: the 3-bit weights and lossy options
hibana serve muse --exact           # Meta's release, exactly
hibana serve muse --throughput      # the release, up to 16 requests together
hibana chat muse
```

It serves text only (the checkpoint's vision tower is not loaded) and drafts with Meta's DFlash2 draft. `exact` and
`throughput` serve the release's own weights and verify every draft exactly; [`fast`](#fast) serves mixed 3-bit weights.
`exact` decodes up to 4 requests together, `fast` and `throughput` up to 16. `exact` keeps all K/V in BF16; `fast` keeps
the full layers' in FP8, `throughput` in NVFP4. The SSD tier is on in `fast` only, and constrained output is rejected
([API](api.md#constrained-output)).

## Fast

| Setting | `fast` | What it does |
|---|---|---|
| `HIBANA_MUSE_WEIGHTS` | `w3` | the pinned mixed checkpoint (`W3_PIN` in `model/muse/config.py`): 3-bit, NVFP4 and FP8 projections trained at those formats against the BF16 model; `release` serves Meta's, a directory another |
| `HIBANA_MUSE_LM_HEAD`, `HIBANA_MUSE_DRAFT` | `w3` | [3-bit reads](#3-bit-reads) of the head and the draft |
| `HIBANA_MUSE_PREFILL` | `fp4` | [second copies](#prefill-copies) of the weights for prompts, 13.9 GiB |
| `HIBANA_KV_FORMAT` | `fp8` | the full layers' K/V; NVFP4 there cost these weights 1.2 points of top-token agreement with the BF16 model |
| `HIBANA_SPEC_POLICY`, `HIBANA_SPEC_LOOKUP` | `budget`, `47` | rows by their worth, and [copied drafts](#the-draft) |
| `HIBANA_SPEC_TREE` | `32` | one request: [the draft's other choices](#the-draft) verified beside its best block |
| `HIBANA_MAX_BATCH` | `16` | [requests decoded together](#more-requests-and-the-ssd-tier) |
| `HIBANA_SSD` | `1` | [cached prefixes](#more-requests-and-the-ssd-tier) that memory drops, or that a restart would lose, are read back from the drive |

Drafts are accepted exactly, so what `fast` changes in the answers comes from the weights, the head and the K/V. Against
`exact`, infer-bench's scored run (770 answers, prompts included; the mean of two runs) reads x1.26 [1.22, 1.30] and
-0.7 points [-1.7, +0.3]. The prompt states the date, which alone moves the length of the replies: the two runs, a
different date in each, read x1.31 and x1.24. The lossy gate (one GB10), run while `exact` kept NVFP4 K/V, reads one
request's decoding at x1.25 [1.21, 1.29] over 28 prompts, and +0.0 points [-0.5, +0.5] over 4,733 questions at four
requests: GSM8K -0.7 [-1.3, -0.0] (McNemar p 0.06), HumanEval -1.8 [-5.0, +1.3], MBPP +1.2 [-1.2, +3.6], MGSM +0.2
[-0.4, +0.8]. On its hard battery MMLU-Pro reads +1.1 [-0.3, +2.6], GPQA Diamond -0.5 [-5.0, +4.0] (198 questions),
IFEval -1.3 [-3.7, +1.1] and WMT24++ translation -0.1 [-0.4, +0.2] chrF++. `fast` holds 34.6 GiB beside the K/V where
`exact` holds 19.8.

[Relaxed acceptance](operations.md#settings) stays off: `HIBANA_ACCEPT_DEFAULT=3:2.0` with `HIBANA_ACCEPT_SOFT=0.5`
reads x1.49 in infer-bench against that earlier `exact`, but -1.0 [-1.4, -0.6] chrF++ on WMT24++ and -4.5 points [-9.0,
-0.1] on GPQA Diamond; 2:1.0 with 0.25 is only x1.03 [1.00, 1.06] as fast as exact acceptance, at -0.5 [-0.9, -0.1]
chrF++.

## The model

A dense decoder of 52 layers: three sliding-window layers with RoPE, then one layer that attends everything and has no
positions, thirteen times. Hidden size 6,656, SwiGLU width 19,968, 32 query and 2 KV heads of 128, window 2,048.

- **Norms.** Each sublayer is normalized before and after; the stored weights are offsets from 1, except the final
  norm's. The embedding, the queries and the keys pass an RMS norm without weights.
- **Attention.** The scores are scaled by 3.87 / sqrt(128), and a sigmoid gate multiplies the output.
- **Logits** are multiplied by 0.196 and softcapped at 20.
- **Formats.** Meta trained the checkpoint for its formats: the FFN is NVFP4 in weights and activations; the attention
  projections, the embedding and the head are NVFP4 weights under BF16 activations; the full layers' K/V was trained in
  NVFP4 and the window layers' in BF16. A decode token reads 14.9 GB of weights.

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
pool: in `exact` as BF16 (13,312 bytes a token; `HIBANA_KV_FORMAT=sim-bf16`, a BF16 pool whose writes are not rounded),
in `fast` as FP8 and in `throughput` as NVFP4 (3,744 bytes). The 39 window layers keep theirs in the sliding pool
(`cache/sliding_pool.py`), in BF16 whatever `HIBANA_KV_FORMAT` says (`Target.window_kv_bf16`): a running request holds
its last window there, a cached prefix's snapshot the window before it.

## Arithmetic

- **Weight-only products** (attention projections, head, the draft) run on FlashInfer's CuTe DSL BF16 x NVFP4 GEMM. Its
  tiles give the same bits, so `model/muse/linear.py` picks the fastest for the row count: 16 x 64 up to 16 rows, 32 x 64
  up to 64, 64 x 128 beyond. Up to 64 rows most shapes take `kernels/fp4.py` instead, with a tiling per shape and row count:
  the same bits, but from 49 rows the products with 19,968 and 33,280 inputs add up in three parts (the same error). Prefill splits a chunk's products into pieces of at most 1,024 rows, 512 for the draft's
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

So the two engines differ by as much as rounding noise at the input moves one of them; the model amplifies such noise.

Over infer-bench's core preset (770 answers in five tasks: code, MGSM, MMLU-Pro, RULER v2 at 32K, tool calls) `exact` gets
94.0% right, vLLM on the same checkpoint 93.4% and Meta's unquantized BF16 checkpoint on this engine 93.5%: no
difference beyond noise (`exact` against vLLM +0.6 points, 95% interval -0.5 to +1.8).

### More requests and the SSD tier

infer-bench, short prompts: total output tokens/s and the median wait for the first token. Room for 16 is the mean of two
runs; the others are one run, two at 4 clients, and read the 3-bit weights past 64 rows with an untuned kernel setting, which
costs up to 6% from 8 clients on:

| Prompts | Clients | Room for 4 | Room for 8 | Room for 16 (`fast`) |
|---|---:|---:|---:|---:|
| MGSM | 4 | 252.0, 0.33 s | not run | 243.3, 0.33 s |
| | 8 | 252.8, 3.87 s | 375.2, 0.37 s | 388.7, 0.38 s |
| | 16 | 252.2, 11.30 s | 374.9, 5.24 s | 499.0, 0.51 s |
| Programs | 4 | 266.0, 0.33 s | not run | 261.5, 0.33 s |
| | 8 | 270.1, 2.87 s | 393.5, 0.38 s | 419.1, 0.39 s |
| | 16 | 266.6, 9.28 s | 403.9, 4.21 s | 525.0, 0.53 s |
| Chat, T = 1 | 4 | not run | not run | 137.8, 0.22 s |
| | 8 | 139.1, 7.14 s | 218.1, 0.25 s | 224.9, 0.25 s |
| | 16 | 139.3, 20.22 s | 220.5, 8.98 s | 305.3, 0.34 s |

Room for 16 costs 2 to 3% of the total at 4 clients and nothing at one (97.4 tokens/s on programs, 96.9 with room for 4);
`HIBANA_MAX_BATCH=4` takes it back. Each request decodes slower beside more others: MGSM's median is 67 tokens/s at 4, 53 at
8 and 34 at 16.

With the SSD tier, four prompts of 28K to 31K tokens stored before a restart of the server got their first token in 0.26 to
0.33 s after it, where prefilling them took 7.0 to 7.8 s; two of 8K and 9K took 0.21 to 0.23 s instead of 1.7 to 2.2. The
replies equal those of a hit in memory but for a few, mostly a restarted server's first: greedy replies can differ with
the rows verified, and repeated hits in memory did so too.

## The draft

Meta's draft has five sliding-window layers and a block of 16: the pending token and 15 drafts. It reads the target's
embeddings before their norm and the outputs of the target layers it names, and its logits take neither the multiplier
nor the softcap. `throughput` verifies 7 drafts from 8 requests on (`HIBANA_SPEC_DEPTHS=8:7,16:7`): past about 128 rows
the products are bound by compute, so a deep tail costs more than it returns.

[Adaptive verification](operations.md#adaptive-verification-dflash2) (`HIBANA_SPEC_POLICY=budget`) is available and off:
up to 128 rows a verified row costs about 0.2 ms of an 80 to 90 ms forward, so verifying fewer saves little. In
`throughput`, 512-token replies to 16 short prompts, total tokens/s, one run each (greedy / T = 1):

| Verification | 8 requests | 16 requests |
|---|---|---|
| Fixed, 7 drafts (the default) | 234.3 / 226.6 | 387.9 / 370.9 |
| Adaptive, up to 7 | 226.5 / 222.2 | 391.4 / 358.6 |
| Adaptive, up to 11 | 228.1 / 214.6 | 372.9 / 344.7 |

That table is the pinned release's. A mixed 3-bit checkpoint pays for rows in steps of 16 (4 requests, 4K cached tokens:
61 ms at 16 rows, 69 at 32, 76 at 48, 82 at 64), so there it pays to verify fewer, and to copy. With
`HIBANA_SPEC_POLICY=budget` and `HIBANA_SPEC_LOOKUP=47`, against a fixed 15 with the same relaxed acceptance (2:1.0,
s 0.25), four requests, tokens/s by request: code x1.09 +- 0.05, replies that copy a file x1.30 +- 0.09, 8K retrieval
and quoting x1.05 +- 0.06, math in nine languages x1.03 +- 0.04, sampled reasoning x0.99 +- 0.02. One request, copied drafts
alone: a file x1.23 +- 0.07, 8K x1.20 +- 0.16, code x1.02 +- 0.01; with exact acceptance a file x1.27 +- 0.08, 8K
x1.17 +- 0.11, 32K x1.14 +- 0.07. Those runs still relaxed copied drafts too. They are now accepted exactly:
over 36 files to copy with one name changed (3:2.0), relaxed copying left 59 old names behind, exact copying 36, as many
as without copying, at no loss of speed.

With `HIBANA_SPEC_TREE=32` a round of one request also verifies the draft's second and third choices where its
best block is unsure: a tree of at most 32 rows in up to four packed sequences (`engine/draft_tree.py`), accepted
exactly: a greedy round follows the target's top tokens from node to node, a sampled one a draw from its law at each.
A round takes about 4 ms longer. Decoding tokens/s of one request in `fast` against the block alone, paired by prompt,
+- one standard error; 48 rows read the same, as did the draft's NVFP4 weights in place of its 3-bit copies:

| | Code | Math, nine languages | Reasoning | Copying a file | 8K | 32K |
|---|---|---|---|---|---|---|
| Greedy | x1.16 +- 0.05 | x1.11 +- 0.02 | x1.15 +- 0.04 | x1.08 +- 0.06 | x1.09 +- 0.06 | x1.00 +- 0.04 |
| T = 1 | x1.07 +- 0.03 | x1.08 +- 0.03 | x1.03 +- 0.01 | x1.16 +- 0.04 | x1.01 +- 0.05 | - |

Past its 2,048-token window the draft reads the pages the target attends to most (HiDraft,
[operations](operations.md#settings)), ranked by the queries and keys of layer 27, the middle full layer. Its pages go to
`draft-pages/` under this target's SSD directory, with the SSD tier off too. `HIBANA_HIDRAFT=0` keeps the window.
On NVIDIA SPEED-Bench (setup [below](#speed), an earlier weight-only kernel) it gives 1.06x the window's total tokens/s
over 18 cells, 0.93x to 1.45x a cell: the gain is in low-entropy replies, and four long prompts leave little decoding to
speed up. Geometric means over the three entropies:

| Requests | 8K | 16K | 32K |
|---|---|---|---|
| 1 | 1.14x | 1.13x | 1.03x |
| 4 | 1.07x | 1.02x | 0.97x |

Replies that copy from the prompt gain most: on RULER v2 one request decodes at 1.46 to 1.67 times the window's speed.

## 3-bit reads

Two settings, both on in `fast` and off elsewhere, replace a round's reads outside the 52 layers by 3-bit ones ([w3](../hibana/kernels/w3.py)):

- `HIBANA_MUSE_LM_HEAD=w3`, for `HIBANA_MUSE_WEIGHTS` with a BF16 head (2.7 GB, read by verification and by the draft's
  selector): a 3-bit copy (0.55 GB) scores the vocabulary and the BF16 rows score its best 128 tokens again. One read of
  16 rows takes 2.6 ms instead of 11.7. On 36,608 verification rows of 32 replies the BF16 argmax was always among the
  copy's best 32 and the final argmax never changed. At temperature 1 (top-p 0.95, top-k 64) the total variation from the
  BF16 head's law averages 1e-5; BF16's own rounding of the logits is worth 1e-3. Without top-k and top-p it is 4e-5.
- `HIBANA_DRAFT_HEAD=w3` gives that read to the draft's selector alone and leaves verification on the BF16 head.
- `HIBANA_MUSE_DRAFT`, for any weights, changes what the draft reads: `w3-conv` its convolutions' ten BF16 projections in
  3-bit copies (0.30 ms a round instead of 1.04), `w3` its NVFP4 projections too (4.5 ms instead of 6.1). Drafting for
  the same 12,035 tokens, `w3-conv` changed the tokens a round by -0.1% +- 0.4, `w3` by -1.9% +- 0.7.

## Prefill copies

`HIBANA_MUSE_WEIGHTS=DIR` serves the BF16 checkpoint, or one whose projections are each 3-bit, NVFP4, FP8 or BF16, in place
of the pinned release. The 3-bit kernel is bound by its FP32 group scales at 119 TFLOP/s, so a prefill chunk runs at about
half the pinned release's speed. `HIBANA_MUSE_PREFILL` gives calls of more than 64 rows second copies of the weights; it is
`fp4` in `fast` and `exact` (none) elsewhere, and the others change the logits of the prompt. With `HIBANA_KV_FORMAT=fp8` such a call's full
layers also run [their own attention kernel](../hibana/kernels/csrc/muse_attn.cu), which rounds the queries and the attention
weights to FP8, and the last layer computes only its keys and values and the prompt's last row. One GB10, a mixed 3-bit
checkpoint, FP8 K/V (NVFP4 for `exact`'s speed), KL and top-1 agreement against its own `exact` prefill over eight texts of
2,048 tokens:

| Setting | Formats | 32K prompt, tok/s | Extra memory | KL | Same top token |
|---|---|---|---|---|---|
| `exact` | the checkpoint's | 1,402 | 0 | reference | reference |
| `fp8` | MXFP8 on both sides | 2,390 | 24.9 GiB | 0.028 | 96.9% |
| `fp4` | NVFP4 on both sides for q, the gate and the MLPs, MXFP8 for k, v and o | 4,190 | 13.9 GiB | 0.055 | 94.5% |

The pinned release reads the same prompt at 2,719 tok/s. There the settings copy its attention alone: `fp4`
reads 4,010 tok/s with FP8 K/V. The copies are encoded at every start, which then takes about 30 s instead of 7.

## Chat format

A reply is a sequence of messages, each to a recipient: those to itself are the reasoning, those to the user the
content, those to a tool the calls. The efforts are `low`, `medium`, `high` and `xhigh` (the default); `none` and
`minimal` ask for `low`, since the template cannot turn thinking off.

## Speed

NVIDIA SPEED-Bench's throughput prompts on one GB10: greedy, low effort, up to 1,024 tokens a reply, total tokens/s with the
prefills, one run each of 8 prompts a cell (16 at 8 requests, 32 at 16), Hibana / vLLM:

| Prompt | Requests | Low entropy | Mixed | High entropy | Geometric mean |
|---|---|---|---|---|---|
| 8K | 1 | 54.4 / 31.7 | 38.0 / 31.6 | 23.3 / 19.3 | 1.36x |
| 8K | 4 | 116.1 / 72.4 | 100.0 / 76.2 | 56.5 / 48.7 | 1.35x |
| 8K | 8 | 150.0 / 100.0 | 130.4 / 104.4 | 94.7 / 76.9 | 1.32x |
| 8K | 16 | 167.9 / 118.5 | 166.2 / 117.8 | 125.9 / 87.5 | 1.42x |
| 32K | 1 | 32.4 / 22.3 | 32.0 / 24.1 | 19.3 / 14.8 | 1.36x |
| 32K | 4 | 57.9 / 37.5 | 40.9 / 29.3 | 35.8 / 26.3 | 1.43x |

Hibana ran `exact` up to 4 requests and `throughput` above. vLLM served the same checkpoint, draft and rendered prompts with
BF16 K/V, 15 drafts up to 4 requests and 7 above, its weight-only products on b12x (the kernels it picks by default did not
load on the tested driver) and its default of 2,048 scheduled tokens a step.

A step prefills one request, so prompts that arrive together finish in turn. The rows at 8 and 16 requests predate this:
with 4 prompts of 7,400 tokens it brought the mean time to first token from 9.5 to 7.1 s (the first from 6.7 to 3.4 s),
with 8 from 17.0 to 13.7 s.
