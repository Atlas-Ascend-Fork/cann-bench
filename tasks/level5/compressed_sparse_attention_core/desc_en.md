# CompressedSparseAttentionCore Operator API

Versions: 2026 - 10 - 30, with quality revisions. The task definition for level5 remains unchanged. This revision checks the reference, valid input domains, and test evidence for CPU, without declaring new NPU accuracy, latency, or hardware lower bounds measurements.

## 1. Operator Overview

Core subgraphs of V4 CSA: Compressed KV sparse entries and 128 sliding window entries share a sink-softmax; no compressor or index search involved.

Reference calculation process: Legal compressed block index → 128 sliding window and sparse compression KV combined reading → QK dot product → stable normalization with sink → shared KV weighted aggregation.

### Evaluation boundary of this evaluation

Includes joint reading of two KV time domains, sliding windows of 128, completion boundaries of compression blocks, padding of -1, and per-head sinks.
Does not include compressors, Lightning Indexer/top-k searches, Q/O projections, RMSNorm, RoPE/inverse RoPE, FP4/FP8 caching, and persistent cache updates.
The output is a subgraph result of the official core attention position, not the complete CSA layer. compressed_kv is already the compressed result, and average pooling is used instead of the official compressor.

## 2. Operator Definition


Fixed compression ratio $r=4$Sliding windows $W=128$. Chapter 1 $i$ number of query positions $t=query\_start+i$.
Original cache start point $a=\max(0,query\_start-127)$Length. $L_w=S+\min(query\_start,127)$.
Compression block $j$ At position $4j+3$ Completed, valid indices satisfied $4(j+1)\le t+1$For example, the location 3 can access the block 0.
Connect the original window $[\max(0,t-127),t]$ with valid compressed entries as $E_t$Both representations are retained even if they cover the same original tokens.
\[
z_{h,j}=\mathrm{scale}\,q_{t,h}^T E_{t,j},\quad
m_h=\max(\max_j z_{h,j},s_h),\quad
y_{t,h}=\frac{\sum_j e^{z_{h,j}-m_h}E_{t,j}}
{\sum_j e^{z_{h,j}-m_h}+e^{s_h-m_h}}.
\]
Both branches must share the same denominator; cannot be summed after softmax; sink has no corresponding non-zero value.


## 3. API Specification

```text
compressed_sparse_attention_core(Tensor query, Tensor compressed_kv, Tensor window_kv, Tensor compressed_indices, Tensor attn_sink, int query_start=0, float scaleValue=-1.0) -> Tensor y
```

### Input

| Parameter | Shape | dtype | Meaning |
|---|---|---|---|
| `query` | `[B,S,H,D]` | float16 / bfloat16 / float32 | Queries that have completed projection and position processing |
| `compressed_kv` | `[B,C,D]` | float16 / bfloat16 / float32 | Compressed and processed shared K=V; C=floor((query_start +S)/4) |
| `window_kv` | `[B,Lw,D]` | float16 / bfloat16 / float32 | Time-continuous shared K=V original cache; start point max(0, query_start - 127) |
| `compressed_indices` | `[B,S,K]` | int32 | Each row has a unique valid compression block ID and has been completed; -1 is padding |
| `attn_sink` | `[H]` | float32 | Per-head sink logits; only enter the softmax denominator |

### Output

| Parameter | Shape | dtype | Meaning |
|---|---|---|---|
| `y` | `[B,S,H,D]` | float16 / bfloat16 / float32 | Inverse RoPE/output projection before core output; same dtype as query |

### Supports range and constraints

B∈[1,4], S∈[1,128], H∈[1,128], D∈[1,512], K∈[1,1024], query_start∈[0,32768].
C=floor((query_start +S)/4), can be 0; K can be greater than the number of visible blocks at that time, excess slots filled with -1
Each line should have unique and valid compression IDs, within the range of [0, C), and meet the block completion boundaries. Invalid/duplicate/future IDs do not belong to the valid input domain of Core.
The query should have the same data type and dimension as the two KVs. Each KV should have only one shared header, and K=V. The input already includes the necessary position processing, and it is not required that the two KVs have equal values.
The query/KV is limited and exists in [-8,8]; the sink is FP32 and exists in [-20,20]; scaleValue is limited, with positive values ≤ 1, otherwise it automatically becomes 1 /sqrt(D).
The version of FP16/FP32, reducing D/H/K and explicit scaling are portable extensions of the benchmark. The official V4 core reference is BF16, with D=512.

The API only defines a limited number of valid inputs, and does not mix expected exceptions into the 20 scoring cases. This version does not make NaN/Inf semantic commitments. The shape checks in the code do not mean that all valid domains have been exhaustively checked.

## 4. Accuracy Requirements

For inputs corresponding to Golden/bench, FP16, BF16, FP32, the core calculation should use FP32. The developer FP64 uses FP64 throughout the entire input process. The input dtype should be switched back to y. Oracle provides FP64 for inputs, and the output should remain in FP64 format. False FP64 values are not allowed.
FP32 inputs the dot product of QK, which uses block-based explicit FP32 multiplication and reduction. It restricts the accumulation order of BLAS to avoid the impact of large logits on the output. The FP16 / BF16 paths still use the FP32 core computation. The FP64 oracle remains true FP64. The test range and accuracy thresholds remain unchanged.
Independent CPU self-test uses: FP32 `rtol=1e-4, atol=1e-5`; FP16 `rtol=3e-3, atol=3e-4`; BF16 `rtol=2e-2, atol=2e-3`.
These are the verification thresholds for this package, and do not cover the official accuracy checker of the repository. For official launch, it is still necessary to use the repository checker and the same accuracy reference to verify the NPU candidates. Thresholds at the operator level that have not been calibrated on real machines are not written down.
This implementation does not promise to be identical bit by bit with publicly available low-precision kernels, and cannot use the speed of the serial/block PyTorch Golden as a competitive performance baseline.

## 5. Standard Golden Code

The content below is word-for-word consistent with the golden.py in the same directory, with the same entry points, oracle, and bench signatures.

```python

import math

import torch


COMPRESSION_RATIO = 4
WINDOW_SIZE = 128


def _validate(
    query,
    compressed_kv,
    window_kv,
    compressed_indices,
    attn_sink,
    query_start,
    scaleValue,
):
    if query.ndim != 4 or compressed_kv.ndim != 3 or window_kv.ndim != 3:
        raise ValueError("Expected query[B,S,H,D] and two KV tensors[B,N,D]")
    b, s, h, d = query.shape
    if min(b, s, h, d) < 1 or query_start < 0:
        raise ValueError("Nonempty query and nonnegative query_start required")
    start = max(0, query_start - WINDOW_SIZE + 1)
    if window_kv.shape != (b, query_start + s - start, d):
        raise ValueError("window_kv must cover [max(0,query_start-127),query_start+S)")
    if compressed_kv.shape != (b, (query_start + s) // COMPRESSION_RATIO, d):
        raise ValueError("compressed_kv must contain all completed prefix blocks")
    if compressed_indices.ndim != 3 or compressed_indices.shape[:2] != (b, s):
        raise ValueError("compressed_indices must have shape [B,S,K]")
    if compressed_indices.shape[-1] < 1 or attn_sink.shape != (h,):
        raise ValueError("K must be positive and attn_sink must have shape [H]")
    if compressed_indices.dtype not in (torch.int32, torch.int64):
        raise ValueError("Indices must be integer tensors")
    if query.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        raise TypeError("query must use a supported floating-point dtype")
    if compressed_kv.dtype != query.dtype or window_kv.dtype != query.dtype:
        # The internal FP32 working query is passed only to _compute, not here.
        raise TypeError("Query and both KV inputs must share dtype")
    if attn_sink.dtype not in (torch.float32, torch.float64):
        raise TypeError("attn_sink must be FP32, or FP64 for the oracle")
    if isinstance(query_start, bool) or not isinstance(query_start, int):
        raise TypeError("query_start must be an integer")
    if (
        isinstance(scaleValue, bool)
        or not isinstance(scaleValue, (float, int))
        or not math.isfinite(scaleValue)
    ):
        raise ValueError("scaleValue must be finite")
    if any(
        x.device != query.device
        for x in (compressed_kv, window_kv, compressed_indices, attn_sink)
    ):
        raise ValueError("All inputs must be on the same device")


def _fp32_query_key(query, entries):
    """Explicit FP32 products and reductions; bound the temporary by two tiles.

    FP32 public outputs face the strictest checker. Large finite logits make
    BLAS-dependent dot accumulation visible after softmax and cancellation.
    The reduction stays FP32 and does not change any input values or threshold.
    """
    b, s, h, _ = query.shape
    count = entries.shape[2]
    scores = query.new_empty((b, s, h, count))
    for head in range(0, h, 8):
        for entry in range(0, count, 64):
            products = (
                query[:, :, head : head + 8, None, :]
                * entries[:, :, None, entry : entry + 64, :]
            )
            scores[:, :, head : head + 8, entry : entry + 64] = products.sum(dim=-1)
    return scores


def _compute(
    query,
    compressed_kv,
    window_kv,
    compressed_indices,
    attn_sink,
    query_start,
    scaleValue,
    explicit_fp32_dot=False,
):
    """Bound temporary memory by query tiling; arithmetic follows query dtype."""
    b, s, h, d = query.shape
    c = compressed_kv.shape[1]
    scale = d**-0.5 if scaleValue <= 0 else scaleValue
    start = max(0, query_start - WINDOW_SIZE + 1)
    batch = torch.arange(b, device=query.device)[:, None, None]
    offsets = torch.arange(WINDOW_SIZE, device=query.device)
    outputs = []
    for lo in range(0, s, 16):
        hi = min(lo + 16, s)
        positions = query_start + torch.arange(lo, hi, device=query.device)
        # A fixed-width window is padded on the left near the start of a sequence.
        raw_positions = positions[:, None] - WINDOW_SIZE + 1 + offsets[None, :]
        raw_valid = raw_positions >= 0
        raw_ids = (raw_positions - start).clamp(min=0)
        raw = window_kv[batch, raw_ids[None, :, :], :].to(query.dtype)
        ids = compressed_indices[:, lo:hi, :].long()
        valid = (ids >= 0) & (ids < c)
        valid = valid & ((ids + 1) * COMPRESSION_RATIO <= positions[None, :, None] + 1)
        if c:
            comp = compressed_kv[batch, ids.clamp(min=0, max=c - 1), :].to(query.dtype)
        else:
            comp = torch.zeros((*ids.shape, d), dtype=query.dtype, device=query.device)
        entries = torch.cat((raw, comp), dim=2)
        mask = torch.cat((raw_valid[None, :, :].expand(b, -1, -1), valid), dim=2)
        scores = (
            _fp32_query_key(query[:, lo:hi], entries)
            if explicit_fp32_dot
            else torch.einsum("bshd,bsed->bshe", query[:, lo:hi], entries)
        ) * scale
        scores = scores.masked_fill(~mask[:, :, None, :], -torch.inf)
        sink = attn_sink.to(query.dtype)[None, None, :, None]
        maximum = torch.maximum(scores.amax(dim=-1, keepdim=True), sink)
        weights = torch.exp(scores - maximum)
        denominator = weights.sum(dim=-1, keepdim=True) + torch.exp(sink - maximum)
        outputs.append(torch.einsum("bshe,bsed->bshd", weights / denominator, entries))
    return torch.cat(outputs, dim=1).contiguous()


def compressed_sparse_attention_core(
    query: torch.Tensor,
    compressed_kv: torch.Tensor,
    window_kv: torch.Tensor,
    compressed_indices: torch.Tensor,
    attn_sink: torch.Tensor,
    query_start: int = 0,
    scaleValue: float = -1.0,
) -> torch.Tensor:
    """Return [B,S,H,D] in query dtype; use FP32, or genuine FP64, arithmetic.

    window_kv has absolute origin max(0,query_start-127); compressed block j has
    completion position 4*j+3. Valid indices are unique per row; -1 is padding.
    Inputs have already received any model projection/normalization/RoPE.
    """
    _validate(
        query,
        compressed_kv,
        window_kv,
        compressed_indices,
        attn_sink,
        query_start,
        scaleValue,
    )
    accumulation_dtype = (
        torch.float64 if query.dtype == torch.float64 else torch.float32
    )
    return _compute(
        query.to(accumulation_dtype),
        compressed_kv,
        window_kv,
        compressed_indices,
        attn_sink,
        query_start,
        scaleValue,
        explicit_fp32_dot=query.dtype == torch.float32,
    ).to(query.dtype)


def compressed_sparse_attention_core_oracle(
    query: torch.Tensor,
    compressed_kv: torch.Tensor,
    window_kv: torch.Tensor,
    compressed_indices: torch.Tensor,
    attn_sink: torch.Tensor,
    query_start: int = 0,
    scaleValue: float = -1.0,
) -> torch.Tensor:
    """Dtype-preserving hook: evaluator FP64 inputs yield a genuine FP64 result."""
    _validate(
        query,
        compressed_kv,
        window_kv,
        compressed_indices,
        attn_sink,
        query_start,
        scaleValue,
    )
    return _compute(
        query,
        compressed_kv,
        window_kv,
        compressed_indices,
        attn_sink,
        query_start,
        scaleValue,
    )


def compressed_sparse_attention_core_bench(
    query: torch.Tensor,
    compressed_kv: torch.Tensor,
    window_kv: torch.Tensor,
    compressed_indices: torch.Tensor,
    attn_sink: torch.Tensor,
    query_start: int = 0,
    scaleValue: float = -1.0,
) -> torch.Tensor:
    """Same-precision correctness reference; NOT a measured performance baseline."""
    return compressed_sparse_attention_core(
        query,
        compressed_kv,
        window_kv,
        compressed_indices,
        attn_sink,
        query_start,
        scaleValue,
    )


def get_input(
    query: torch.Tensor,
    compressed_kv: torch.Tensor,
    window_kv: torch.Tensor,
    compressed_indices: torch.Tensor,
    attn_sink: torch.Tensor,
    query_start: int = 0,
    scaleValue: float = -1.0,
    **kwargs,
):
    """Make causal, unique index rows from seeded generator inputs, for ALL paths.

    An all--1 source row stays all padding. Other rows include the latest completed
    block and block zero when space permits, followed by input-dependent remote
    blocks. Short prefixes pad with -1. No randomness is introduced here and the
    seeded source indices affect selection. This is untimed structural input setup,
    not index search inside the operator. No external files are consulted.
    """
    _validate(
        query,
        compressed_kv,
        window_kv,
        compressed_indices,
        attn_sink,
        query_start,
        scaleValue,
    )
    b, s, k = compressed_indices.shape
    c = compressed_kv.shape[1]
    source = compressed_indices.detach().cpu().tolist()
    result = torch.full((b, s, k), -1, dtype=compressed_indices.dtype)
    for bi in range(b):
        for si in range(s):
            limit = min(c, (query_start + si + 1) // COMPRESSION_RATIO)
            row = source[bi][si]
            if not limit or all(x == -1 for x in row):
                continue
            count = min(k, limit)
            choices = [limit - 1, 0] + [abs(x) % limit for x in row if x != -1]
            choices += [(i * limit) // count for i in range(count)]
            seen, selected = set(), []
            for value in choices:
                if value not in seen:
                    seen.add(value)
                    selected.append(value)
                if len(selected) == count:
                    break
            result[bi, si, :count] = torch.tensor(selected, dtype=result.dtype)
    return [
        query,
        compressed_kv,
        window_kv,
        result.to(compressed_indices.device),
        attn_sink,
    ]
```

## 6. Test cases and acceptance

There are exactly 20 publicly available Core candidate examples. Smoke is a subset of ID, 1, 9, 15, and 18. These examples cannot be repeated in the scoring denominator. There are also 80 internal examples (ID, 21 – 100). Both public and internal input domains have been checked in this revision. Boundary examples are classified separately and not used as evidence of representative workload.
Usage quotas include 4 hotspots, 4 morphologies, 3 tail blocks, 3 accuracy, 3 attributes, 2 boundaries, and 1 performance. Hotspots are the core dimensions of the model or representative scenarios, not the actual rankings of hotspots measured by the platform.

| ID | Main purpose | Summary of input dimensions | dtype | Key design considerations |
|---:|---|---|---|---|
| 1 | hotspot | [1, 16, 64, 512]; t0=0; K=4 | bfloat16 | V4-Flash-head-dim-short-prefill |
| 2 | hotspot | [1, 1, 128, 512]; t0=4095; K=1024 | bfloat16 | V4-Pro-head-dim-topk-decode |
| 3 | hotspot | [1, 16, 64, 512]; t0=512; K=128 | bfloat16 | V4-head-dim-history-chunk |
| 4 | hotspot | [2, 1, 64, 512]; t0=8192; K=512 | bfloat16 | V4-Flash-batched-decode |
| 5 | shape | [1, 1, 1, 8]; t0=0; K=1 | float32 | tiny-no-compressed-block |
| 6 | shape | [2, 64, 8, 64]; t0=0; K=16 | float16 | small-prefill-batch |
| 7 | shape | [1, 1, 16, 128]; t0=32768; K=128 | bfloat16 | 32K-context-sparse-decode |
| 8 | shape | [1, 64, 16, 128]; t0=512; K=128 | float16 | multi-query-shared-kv |
| 9 | tail | [1, 3, 3, 63]; t0=127; K=31 | float16 | tail-window-eviction-D63-K31 |
| 10 | tail | [1, 7, 5, 65]; t0=130; K=33 | bfloat16 | tail-query-D65-K33 |
| 11 | tail | [2, 5, 7, 31]; t0=3; K=3 | float32 | tail-block-completion-D31 |
| 12 | dtype | [1, 17, 4, 64]; t0=128; K=32 | float32 | fp32-reference-path |
| 13 | dtype | [1, 8, 4, 64]; t0=512; K=64 | float16 | large-logits-stable-softmax |
| 14 | dtype | [1, 8, 4, 64]; t0=128; K=32 | bfloat16 | small-values-sink-dominance |
| 15 | attr | [1, 9, 2, 32]; t0=127; K=32 | float16 | explicit-positive-scale |
| 16 | attr | [1, 8, 2, 16]; t0=0; K=4 | float32 | zero-origin-padding |
| 17 | attr | [1, 1, 2, 32]; t0=3; K=1 | bfloat16 | first-completed-block-visible |
| 18 | boundary | [1, 4, 3, 16]; t0=127; K=32 | float32 | zero-query-constant-kv-analytic |
| 19 | boundary | [1, 8, 4, 64]; t0=512; K=64 | float16 | all-compressed-padding-window-only |
| 20 | perf | [1, 128, 32, 128]; t0=2048; K=256 | bfloat16 | bounded-union-attention-throughput |

### Input generation and fairness

CSA uses the get_input structured index of golden.py, and the same structured input is used for Golden, candidates, and oracle.
All -1 source lines are padded; otherwise, a unique index is generated based on the number of visible blocks, with priority given to the latest completed blocks and blocks of 0. Subsequently, remote blocks driven by random inputs are used to fill in the gaps, and -1 is used when there are insufficient blocks for K.
The construction rules do not read from case_id or external files, nor generate new random numbers; changes in the original seed can affect the remote selection. Input preparation does not count towards kernel time consumption.
Testing with fixed seeds ensures reproducibility, and non-structured values are re-tested with different seeds. CSV and YAML are strictly aligned, without baseline_perf_us or t_hw_us fields.

### Cost boundaries

The maximum total input-output for 20 examples is approximately 4.504 MiB, all of which are less than 1GB. This version does not force an expansion of attention/recursive tasks to achieve large tensor proportions. S/M/L are ranked according to the workload of this operator; this is a bounded Core design, not indicating that the execution cost has passed review.
Million tokens, extremely large batches, complete model layers, and the integration of compressors/indexers are reserved for the Extended solution; NPU still requires manual review of time and peak memory usage.

### Current release conditions

This delivery includes operator definitions, reference implementations, and 20 public examples. The accuracy, performance baseline, and hardware lower bounds of NPU have not been verified; this PR does not include Ascend C implementation and does not change the existing main line scoring set.
Existing public implementations will not disappear due to name or shape changes. The scope of this task and example design do not constitute a commitment to non-reusable public code.

### References

- [DeepSeek V4, v1, §2.3](https://arxiv.org/html/2606.19348v1#S2.SS3)
- [Official model code, fixed submission.](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/5607980f3a4b8ea0371b9f11e1848ac41f14979e/inference/model.py)
- [Official core kernel.](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/5607980f3a4b8ea0371b9f11e1848ac41f14979e/inference/kernel.py)
