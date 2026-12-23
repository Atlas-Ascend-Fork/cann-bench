# TopKTopPSampleV2 Operator API

## 1. Operator Overview

Based on input word frequency logits, topK/topP/minP sampling parameters, and a random sampling weight distribution q, perform topK-topP-minP sampling calculations. When the input is false, output the maximum word frequency index for each batch. `is_need_sample_result` When false, output the maximum word frequency index for each batch. `logits_select_idx`The word frequency distributions after sampling for topK - topP - minP `logits_top_kp_select`; when input `is_need_sample_result` When set to true, output the intermediate calculation results after sampling topK - topP - minP `logits_idx` and `logits_sort_masked`, where `logits_sort_masked` The intermediate result obtained after sampling the word frequency logits using topK - topP - minP`logits_idx` is `logits_sort_masked` The corresponding index in the logits

The sampling mode is determined by: `q` Whether it exists:
- `q` If it exists, proceed to `qSample`: According to `selected_probs / (|q| + eps)` Take the argmax
- `q` If it does not exist, proceed to `argmax`: Directly take the argmax of the filtered probability

**Main Use Cases**:
- Recommendation system candidate ranking
- Top-K filtering for classification results
- Acceleration of search ranking

**Operator Characteristics**:
- Difficulty level: L3 (SortSelect)
- 5 inputs, 4 outputs, 6 attribute parameters
- Supports input in ND format
- Optional attributes: eps, is_need_logits, top_k_guess, ks_max, input_is_logits, is_need_sample_result

## 2. Operator Definition

### Formula

$$
topKValue[b] = {Max(topK[b])}_{s=1}^{\left \lceil \frac{S}{v} \right \rceil }\left \{ topKValue[b]\left \{s-1 \right \}  \cup \left \{ logits[b][v] \ge topKMin[b][s-1] \right \} \right \}\\
  Card(topKValue[b])=topK[b]
$$

$$
topKMin[b][s] = Min(topKValue[b]\left \{  s \right \})
$$

$$
v = 8 * \text{ks\_max}
$$

## 3. API Specification

### Prototype

```python
cann_bench.top_k_top_p_sample_v2(
    Tensor logits,
    Tensor top_k,
    Tensor top_p,
    Tensor q,
    Tensor min_ps,
    float eps=1e-8,
    bool is_need_logits=False,
    int64 top_k_guess=32,
    int64 ks_max=1024,
    bool input_is_logits=True,
    bool is_need_sample_result=False
) -> (Tensor logits_select_idx, Tensor logits_top_kp_select, Tensor logits_idx, Tensor logits_sort_masked)
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| logits | Tensor | Required | Input tensor `logits`, shape `[B, V]` |
| top_k | Tensor | Required | k value sampled per batch, INT32 |
| top_p | Tensor | Required | p value sampled per batch |
| q | Tensor | Required | Random sampling weight distribution, shape and `logits` Consistent; can be a null Tensor indicating no use of qSample |
| min_ps | Tensor | Required | minP value sampled per batch |
| eps | float | 1e-8 | Preventing division by zero in weight sampling |
| is_need_logits | bool | False | Control `logits_top_kp_select` Output conditions |
| top_k_guess | int64 | 32 | The size of candidate logits for each batch when attempting to traverse and sample logits for the topP portion |
| ks_max | int64 | 1024 | The maximum value of topK when sampling in topK, must be a positive integer. |
| input_is_logits | bool | True | Indicates whether the input logits have been normalized. |
| is_need_sample_result | bool | False | Indicates whether intermediate calculation results are output. `logits_idx` and `logits_sort_masked` |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| logits_select_idx | `[B]` | int64 | After calculating topK - topP -sample, the position index in the input logits for the selected word frequencies in each batch. |
| logits_top_kp_select | `[B, V]` | float32 | After calculating topK - topP, the logits that remain unfiltered in the input logits. |
| logits_idx | `[B, V]` | int64 | After calculating topK - topP - minP, the position index in the input logits for the intermediate sampling results in each batch. |
| logits_sort_masked | `[B, V]` | float32 | After calculating topK - topP - minP, the intermediate sampling results in each batch. |

### Data Types

| Input dtype | Output dtype |
|-----------|-----------|
| float16/bfloat16/float32 | int64 |
| float16/bfloat16/float32 | float32 |

### Constraints

- **logits**(Input, FLOAT16, BFLOAT16, FLOAT32, ND): Input word frequencies to be sampled, shape. `[B, V]`.
- **top_k**(Input, INT32): Indicates the value of k for sampling in each batch.
- **top_p**(Input, FLOAT16, BFLOAT16, FLOAT32): Indicates the value of p for sampling in each batch.
- **q**(Input, FLOAT32, ND): Represents the exponentially sampled matrix of sampling outputs from topK to topP. The dimensions and sizes need to be consistent with `logits` Keep consistency; skip qSample when an empty Tensor is provided.
- **min_ps**(Input, FLOAT16, BFLOAT16, FLOAT32): Represents the minP values sampled for each batch.
- **eps**(Input, FLOAT32): Prevents division by zero in weight sampling, recommended to set it to 1e-8.
- **is_need_logits**(Input, BOOL): Control `logits_top_kp_select` Output conditions, recommended to set to False.
- **top_k_guess**(Input, INT64): Represents the size of candidate logits for each batch when attempting to traverse and sample logits for the topP portion, corresponding to the formula. `GuessK`.
- **ks_max**(Input, INT64): Represents the maximum topK value during topK sampling, which must be a positive integer.
- **input_is_logits**(Input, BOOL): Indicates whether the input logits have been normalized, defaulting to True.
- **is_need_sample_result**(Input, BOOL): Indicates whether intermediate calculation results are output, defaulting to False.
- **logits_select_idx**(Output, INT64, ND): Represents the position index of the element with the highest word frequency in the input logits after the topK - topP -sample calculation process.
- **logits_top_kp_select**(Output, FLOAT32, ND): Represents the remaining logits that have not been filtered out from the input logits after the topK - topP calculation process.
- **logits_idx**(Output, INT64, ND): Represents the position index of the intermediate sampling results in the input logits after the topK - topP - minP calculation process.
- **logits_sort_masked**(Output, FLOAT32, ND): Represents the intermediate sampling results after the topK - topP - minP calculation process.

### Sampling/Routing Deterministic Constraints

To ensure that the golden output and NPU output can be compared element by element consistently under equal key scenarios, this operator has the following deterministic requirements for sorting and sampling behavior:

1. **Sorting Stability**: All `topK` and `topP` The filtering step must use**Stable sorting**(stable sort). For elements with equal values, their relative order in the original `logits` must be maintained.
2. **Take the first maximum index**: In `argmax` or `qSample` When taking the maximum value, if multiple positions have the same score, a return must be made.**The first (minimum index)**The maximum position.
3. **Sampling mode**:
   - `q` If it exists, proceed to `qSample`:`selected_probs / (|q| + eps)` Taking argmax afterward;
   - `q` If it does not exist, proceed to `argmax`: Directly take the argmax of the filtered probability.
   - This operator does not pass `torch.multinomial` Random sampling is performed, with all randomness determined by external inputs `q` The tensor is carried.
4. **Requirements for aligning NPU kernel**NPU side implementation must follow the above stable sorting + taking the first maximum index convention. Otherwise, in cases where there are equal keys, there will be issues where the results of golden and NPU diverge, and element-by-element comparison fails.

### Supported Scope

Supported ranges for each input tensor dimension and parameter:

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `ndim`(Number of input dimensions) | 1 ~ 2 | Cases: Actual measurement range |
| `dim_0`(Size of the 0 dimension) | 1 ~ 140 | Cases: Actual measurement range |
| `dim_1`(Size of the 1 dimension) | 32 ~ 153600 | Cases: Actual measurement range |
| `dtype` | bfloat16, float16, float32 | Cases: Actual coverage |
| `eps` | 1e-08 | Cases measured values. |
| `is_need_logits` | False ~ True | Cases: Actual measurement range |
| `top_k_guess` | 12 ~ 32 | Cases: Actual measurement range |
| `ks_max` | 1024 | Cases measured values. |
| `input_is_logits` | False ~ True | Cases: Actual measurement range |
| `is_need_sample_result` | False ~ False | Cases: Actual measurement range |

## 4. Accuracy Requirements

Use [Accuracy Evaluation Standard for Open-Source Ecosystem Operators](https://gitcode.com/cann/opbase/blob/master/docs/en/ops_precision_standard/experimental_standard.md) for validation.

**Error Metrics**:

1. Mean relative error (MERE): The mean relative error across the sampling points.

   $$
   \text{MERE} = \text{avg}(\frac{\text{abs}(actual - golden)}{\text{abs}(golden)+\text{1e-7}})
   $$

2. Maximum relative error (MARE): The maximum relative error across the sampling points.

   $$
   \text{MARE} = \max(\frac{\text{abs}(actual - golden)}{\text{abs}(golden)+\text{1e-7}})
   $$

**Pass Criteria**:

| Data Types | FLOAT16 | BFLOAT16 | FLOAT32 | HiFLOAT32 | FLOAT8 E4M3 | FLOAT8 E5M2 |
|----------|---------|----------|---------|-----------|-------------|-------------|
| **Pass Threshold** | 2^-10 | 2^-7 | 2^-13 | 2^-11 | 2^-3 | 2^-2 |

If the average relative error MERE < Threshold, and the maximum relative error MARE < 10 * Threshold, it is considered passed.

## 5. Standard Golden Code

```python
import torch
import numpy as np


FLT_NEG_INF = float('-inf')
USE_FAST_PROBS = True
ALL_P_MAX = 1.0


NP_TO_TORCH_DTYPE = {
    np.float32: torch.float32,
    np.float64: torch.float64,
    np.int32: torch.int32,
    np.int64: torch.int64,
    np.uint8: torch.uint8,
    np.bool_: torch.bool,
}


def onlySoftmax(x, dim=-1):
    if dim < 0:
        dim = x.dim() + dim

    max_vals = torch.max(x, dim=dim, keepdim=True)[0]
    shifted = x - max_vals
    exp_vals = torch.exp(shifted)
    softmax_output = exp_vals / torch.sum(exp_vals, dim=dim, keepdim=True)
    return softmax_output


def _to_device_tensor(t, device):
    """Convert numpy/torch input to target device"""
    if t is None:
        return None
    if isinstance(t, torch.Tensor):
        return t.to(device)
    # numpy or scalar
    return torch.as_tensor(t).to(device)


def top_k_top_p_sample_v2(
    logits: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    q: torch.Tensor,
    min_ps: torch.Tensor,
    eps: float = 1e-8,
    is_need_logits: bool = False,
    top_k_guess: int = 32,
    ks_max: int = 1024,
    input_is_logits: bool = True,
    is_need_sample_result: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    TopKTopPSampleV2 Golden reference implementation

    Align with real operator API (no post_sample attributes):
    - Execute qSample if q exists
    - Execute argmax if q does not exist
    Return (logits_select_idx, logits_top_kp_select, logits_idx, logits_sort_masked)
    """
    device = logits.device
    logits = _to_device_tensor(logits, device)
    topK = _to_device_tensor(top_k, device)
    topP = _to_device_tensor(top_p, device)
    q = _to_device_tensor(q, device) if q is not None else None
    min_ps = _to_device_tensor(min_ps, device) if min_ps is not None else None

    batch_size, vocab_size = logits.shape

    # Calculating the actual k_max (aligned with the kernel)
    k_max_aligned = (ks_max * 4 + 32 - 1) // 32 * 32 // 4
    k_max = min(k_max_aligned, 1024)

    # Initializing the result tensor
    rs_index = torch.zeros(batch_size, dtype=torch.long, device=device)
    logits_idx = torch.zeros((batch_size, vocab_size), dtype=torch.long, device=device)
    logits_sort_masked = torch.zeros((batch_size, vocab_size), dtype=torch.float32, device=device)

    # Initializing rs_value based on whether logits are needed
    if is_need_logits:
        if input_is_logits:
            rs_value = torch.ones((batch_size, vocab_size), dtype=torch.float32, device=device) * FLT_NEG_INF
        else:
            rs_value = torch.zeros((batch_size, vocab_size), dtype=torch.float32, device=device)
    else:
        rs_value = torch.empty(0, dtype=torch.float32, device=device)

    # compute golden
    for i in range(batch_size):
        original_logits = logits[i].float()

        k_val = topK[i].item()
        top_ks_max = min(k_max, vocab_size)
        use_top_k = (1 <= k_val <= top_ks_max)

        p = topP[i].item()
        use_top_p = p < ALL_P_MAX

        # Descending sorting
        topk_logits, topk_indices = torch.sort(original_logits, dim=-1, descending=True, stable=True)

        # topK
        if use_top_k:
            k_val = min(k_val, vocab_size)
            topk_logits = topk_logits[:k_val]
            topk_indices = topk_indices[:k_val]

        # Normalization
        if input_is_logits:
            topk_probs = onlySoftmax(topk_logits, dim=-1)
        else:
            topk_probs = topk_logits

        # topP
        if use_top_p:
            sorted_probs, sorted_probs_indices = torch.sort(topk_probs, dim=-1, descending=True, stable=True)
            if p > 0:
                probs_sum = sorted_probs.cumsum(dim=-1)
                top_p_mask = (probs_sum - sorted_probs) >= p
            else:
                top_p_mask = torch.ones(sorted_probs.numel(), dtype=torch.bool)
                top_p_mask[0] = False

            top_p_sel = ~top_p_mask
            selected_probs_indices = sorted_probs_indices[top_p_sel]

            if USE_FAST_PROBS:
                selected_indices = topk_indices[selected_probs_indices]
                selected_logits = sorted_probs[top_p_sel]
            else:
                selected_indices = topk_indices[selected_probs_indices]
                selected_logits = topk_logits[selected_probs_indices]

            false_count = (top_p_sel > 0).sum().item()
        else:
            selected_indices = topk_indices
            selected_logits = topk_probs
            false_count = topk_probs.numel()
            top_p_sel = torch.ones(false_count, dtype=torch.bool)

        if p <= 0 and input_is_logits:
            selected_logits[0] = 1

        # minP
        if min_ps is not None:
            min_p = min_ps[i].item()
        else:
            min_p = -1

        if not use_top_k and not use_top_p and min_p < 1:
            selected_indices = torch.arange(len(original_logits), device=device)
            if input_is_logits:
                selected_logits = onlySoftmax(original_logits, dim=-1)
            else:
                selected_logits = original_logits

        if min_p <= 0:
            min_p_sel = torch.ones(false_count, dtype=torch.bool)
        elif min_p < 1:
            min_p_thd = torch.max(selected_logits) * min_p
            sel_prob_mask = selected_logits >= min_p_thd
            min_p_sel = sel_prob_mask
        else:
            min_p_sel = torch.zeros(false_count, dtype=torch.bool)
            min_p_sel[0] = True

        selected_logits = selected_logits[min_p_sel]
        selected_indices = selected_indices[min_p_sel]
        false_count = selected_logits.numel()

        if USE_FAST_PROBS:
            selected_probs = selected_logits
        else:
            if input_is_logits:
                selected_probs = onlySoftmax(selected_logits, dim=-1)
            else:
                selected_probs = selected_logits

        # Sampling logic (real operator semantics): If q exists, use qSample; otherwise, take argmax
        if q is not None:
            q_i = q[i, :false_count]
            q_sample = selected_probs / (q_i.abs() + eps)
            probs_index = q_sample.argmax(dim=0).view(-1)
        else:
            probs_index = selected_probs.argmax(dim=0).view(-1)

        golden_index = selected_indices[probs_index].squeeze(0)
        rs_index[i] = golden_index

        if is_need_logits:
            rs_value[i, selected_indices] = original_logits[selected_indices]

    # Aligned with the output shape of the custom kernel:
    if not is_need_logits:
        rs_value = torch.zeros((batch_size, vocab_size), dtype=torch.float32, device=device)

    if not is_need_sample_result:
        logits_idx = torch.zeros((batch_size, vocab_size), dtype=torch.int64, device=device)
        logits_sort_masked = torch.zeros((batch_size, vocab_size), dtype=torch.float32, device=device)

    return rs_index, rs_value, logits_idx, logits_sort_masked

```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

logits = torch.randn(1, 32000, dtype=torch.float16, device="npu")
top_k = torch.randint(1, 50, (1,), dtype=torch.int32, device="npu")
top_p = torch.tensor([0.9], dtype=torch.float16, device="npu")
q = torch.randn(1, 32000, dtype=torch.float32, device="npu")
min_ps = torch.tensor([0.1], dtype=torch.float16, device="npu")
logits_select_idx, logits_top_kp_select, logits_idx, logits_sort_masked = cann_bench.top_k_top_p_sample_v2(
    logits, top_k, top_p, q, min_ps,
    eps=1e-8, is_need_logits=True, top_k_guess=32, ks_max=1024,
    input_is_logits=True, is_need_sample_result=False
)
```
