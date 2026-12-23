# LinearCrossEntropy Operator API

## 1. Operator Overview

A composite operator that integrates the LM -head projection with the cross-entropy loss. The standard procedure for calculating the loss during LLM training is to first perform... `logits = hidden @ weight^T`([T, H] × [H, V]), then perform a softmax cross-entropy calculation on the logits of [T, V]. The vocabulary size of modern models has reached 12.8 to 15.2 in size (LLaMA3 to 128256, Qwen2 to 152064, DeepSeek to V3, 129280). The resulting fp32 logits form a single matrix with a size of GB. This represents one of the largest individual expenses in terms of training memory usage.

LinearCrossEntropy combines the two steps into a single operator:**The kernel side performs block-based calculations along the word table dimension, using online softmax to maintain the maximum running value and sum of exponents for each token. At the same time, it extracts the target logit, with all results not being stored in memory. T×V logits are involved in this process.**This not only represents the integration of this operator but also the main challenge—requiring close coordination between the block matrix multiplication of CUBE and the online reduction of VEC.

**Main Use Cases**:
- Language modeling losses during pre-training/fine-tuning of LLM (memory bottleneck in large vocabulary scenarios)
- Knowledge distillation, RLHF, etc., require frequent evaluation of the training process for token-level NLL.
- Fused Linear Cross Entropy (standard integration for training frameworks like Liger-Kernel, torch-titan, etc.)

**Operator Characteristics**:
- Difficulty level: L4 (FusedComposite)
- Three inputs (hidden, weight, labels) and one output (scalar loss)
- Integration of CUBE matrix multiplication, online softmax reduction, target logit gathering, and reduction aggregation
- The output is a global scalar, and the kernel needs to perform cross-kernel reduction; mean normalization also requires counting the number of valid tokens
- The intermediate logits are of size T×V, which is much larger than the total input/output data. Not storing logits is key to performance and memory efficiency

## 2. Operator Definition

### Formula

**Projection**(Accumulation of fp32):

$$
\text{logits} = \text{hidden} \cdot \text{weight}^T \in \mathbb{R}^{T \times V}
$$

**Cross-entropy for each token**(Formatted as numerically stable log-sum-exp):

$$
\ell_t = -\text{logits}[t, y_t] + \log \sum_{v=1}^{V} \exp(\text{logits}[t, v]), \qquad y_t = \text{labels}[t]
$$

Tokens from labels[t] that are equal to ignore_index are not included in the calculation ($\ell_t$ Record 0 as not counting towards the valid tokens).

**Aggregation**:

$$
\text{loss} = \begin{cases}
\dfrac{\sum_t \ell_t \cdot [y_t \ne \text{ignore\_index}]}{\sum_t [y_t \ne \text{ignore\_index}]} & \text{reduction} = \text{"mean"} \\[2ex]
\sum_t \ell_t \cdot [y_t \ne \text{ignore\_index}] & \text{reduction} = \text{"sum"}
\end{cases}
$$

### Substeps of calculation

1. **Block-based projection**: Take blocks along the word list dimension `weight[v0:v1]`, logits within the computation block `hidden @ weight[v0:v1]^T`(Accumulation of CUBE, fp32)
2. **Online softmax reduction**: Maintain the running maximum value m and the sum of exponents s for each token. The blocks are arranged in... `s = s_old * exp(m_old - m_new) + s_blk * exp(m_blk - m_new)` Using VEC)
3. **Target logit extraction**: Record when labels[t] falls within the current block `logits[t, labels[t]]` (gather)
4. **Token loss**:`ℓ_t = -target_logit_t + m_t + log(s_t)`Set the token of ignore_index to 0
5. **Global aggregation**Calculate the sum based on reduction or the mean based on the number of valid tokens. Output a scalar value after cross-core reduction

### Comparison with non-fusion implementation

| Items | Non-fusion (matmul + cross_entropy) | LinearCrossEntropy |
|------|----------------------------------|--------------------|
| Intermediate memory | T×V fp32 logits (LLaMA3, approximately 4.2 GB when T = 8192) | O(T) runtime statistics |
| Memory access | Write logits once and read them back once | Logits exist only on the chip level |
| softmax | Two passes (max, sum) or full processing with log_softmax | Single pass online reduction |
| Output | Same as above | Equivalent (numerically, fp32) |

## 3. API Specification

### Prototype

```python
linear_cross_entropy(Tensor hidden, Tensor weight, Tensor labels, str reduction="mean", int ignore_index=-100) -> Tensor loss
```

### Input Parameters

| Parameter | Type | Required | dtype | shape | Description |
|------|------|------|-------|-------|------|
| hidden | Tensor | Yes | bfloat16/float16/float32 | [T, H] | Last layer of hidden states (LM -head input) |
| weight | Tensor | Yes | Consistent with hidden states | [V, H] | LM -head projection weights (word list direction first), logits = hidden @ weight^T |
| labels | Tensor | Yes | int32 | [T] | Target token id, value is [0, V-1] or equal to ignore_index |
| reduction | str | No | - | - | Aggregation method, "mean" (default, normalized by the number of valid tokens) or "sum" |
| ignore_index | int | No | - | - | Ignored label values, default is -100 |

### Output

| Parameter | dtype | shape | Description |
|------|-------|-------|------|
| loss | float32 | [1] | Aggregated cross-entropy loss (fixed output for fp32 regardless of input dtype) |

### Data Types

| hidden/weight dtype | labels dtype | Output dtype | Internal calculations. |
|---------------------|-------------|-----------|---------|
| bfloat16 | int32 | float32 | fp32 |
| float16 | int32 | float32 | fp32 |
| float32 | int32 | float32 | fp32 |

### Constraints

- The dtype of hidden and weight must be the same; labels are fixed at int32
- The second dimension of hidden and weight must be equal (both H)
- The values of labels must fall within [0, V-1] or equal to ignore_index (labels are randomly generated independently by the evaluation framework based on value_range, with value constraints ensured by value_range)
- Reduction only supports "mean" / "sum" (does not support "none", output is fixed as a scalar [1])
- "mean" by**Number of valid tokens**(Number of labels!= ignore_index) Normalization; caller must ensure at least one valid token, otherwise the result is NaN
- Matrix multiplication and log-sum-exp reduction are always fp32; low-precision inputs are upgraded to higher precision for calculation
- Kernel implementation**Do not materialize the complete T×V logits**(Performance constraints); numerically equivalent to Golden's "full logits + cross_entropy"

### Supported Scope

| Dimension / Parameter | Supported values: | Remarks |
|---|---|---|
| `T`(Number of tokens) | 1 ~ 32768 | Hot spot range: 1024 ~ 8192; for large vocabulary (V ≥ 128K) and large T, extreme values are not taken, controlling the intermediate values of a single case within GB |
| `H`(Hidden dimension) | 63 ~ 8192 (including non-aligned values) | Hot spot enumeration: {3584, 4096, 7168, 8192}; Qwen2 -7B / LLaMA3 -8B, LLaMA2 -7B / DeepSeek - V3 / Qwen2 -72B |
| `V`(Vocabulary size) | 100 ~ 200000 (including prime numbers / non-aligned values) | Hot spot enumeration: {32000, 128256, 129280, 152064}; LLaMA2 / LLaMA3 / DeepSeek - V3 / Qwen2 |
| `reduction` | {"mean", "sum"} | Both cases.csv types are covered. |
| `ignore_index` | Any int | cases.csv measured: -100 (default), -1, 0 (triggered batch ignoring with narrow label range), and 999999 (does not hit any label) |
| `hidden` Value range. | Typical [-1, 1] | Robust cases use low-value variants (down to [-0.001, 0.001]) |
| `weight` Value range. | Typical [-0.02, 0.02] | Simulates LM -head initialization scale, logits value O(1); robust cases use low-value variants (down to [-0.001, 0.001]) |
| `labels` Value range. | [0, V-1] | Valid indices of int32 |
| dtype | bfloat16 / float16 / float32 | Covers all three types of cases.csv |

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
import torch.nn.functional as F

"""
PyTorch golden reference implementation of LinearCrossEntropy.

LM-head linear projector and cross-cradon loss: logits = hiidden @light^T
ross = CrossEntropy (logits, labels), supports reduction (mean/sum) and ignore_index.
Kernel side should be split, online softmax, unmaterialized complete [T, V] logits。
plain gold calculates logits and losses (bench syntax) using fp32;
linear_cross_entropy_oracle follows the input accuracy (golden_precision = fp64_cpu is the true value of fp64).
"""


def _linear_cross_entropy_core(
    hidden, weight, labels, reduction, ignore_index, compute_dtype
):
    """Token-chunked reference: retain full vocabulary and global valid-token reduction."""
    if hidden.shape[0] == 0 or reduction not in ("mean", "sum"):
        # Retain legacy edge behavior without extending the declared task domain.
        logits = torch.matmul(hidden.to(compute_dtype), weight.to(compute_dtype).t())
        return F.cross_entropy(
            logits, labels.long(), reduction=reduction, ignore_index=ignore_index
        ).reshape(1)
    weight_c = weight.to(compute_dtype)
    labels_c = labels.long()
    losses = []
    # This controls logits materialization only, not the already-promoted weight.
    for start in range(0, hidden.shape[0], 128):
        logits = torch.matmul(
            hidden[start : start + 128].to(compute_dtype), weight_c.t()
        )
        losses.append(
            F.cross_entropy(
                logits,
                labels_c[start : start + 128],
                reduction="none",
                ignore_index=ignore_index,
            )
        )
    total = torch.cat(losses).sum()
    if reduction == "mean":
        total = total / (labels_c != ignore_index).sum()
    return total.reshape(1)


def linear_cross_entropy(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor,
    reduction: str = "mean",
    ignore_index: int = -100,
) -> torch.Tensor:
    """
    Fusion of LM -head projection + cross-entropy loss (plain golden = bench: calculated with fp32)

    Args:
        hidden: Last layer hidden states of [T, H], bfloat16 / float16 / float32
        weight: Projection weights of [V, H] and LM -head, with dtype consistent with hidden states
        labels: Target token id of [T] (int32), value is [0, V-1] or equal to ignore_index
        reduction: Aggregation method: "mean" (normalized by the number of valid tokens) or "sum"
        ignore_index: Ignored label values, default is -100

    Returns:
        loss: Cross-entropy loss after aggregation of [1], float32
    """
    return _linear_cross_entropy_core(
        hidden, weight, labels, reduction, ignore_index, torch.float32
    )


def linear_cross_entropy_oracle(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor,
    reduction: str = "mean",
    ignore_index: int = -100,
) -> torch.Tensor:
    """Oracle (g): dtype-agnostic, computation accuracy follows input (fp64_cpu corresponds to fp64 true value), not hard-coded.float()"""
    return _linear_cross_entropy_core(
        hidden, weight, labels, reduction, ignore_index, hidden.dtype
    )
```

## 6. Additional Information

### Examples

```python
import torch

T, H, V = 2048, 4096, 128256  # LLaMA3 -8B configuration

hidden = torch.randn(T, H, dtype=torch.bfloat16, device="npu")
weight = torch.empty(V, H, dtype=torch.bfloat16, device="npu").uniform_(-0.02, 0.02)
labels = torch.randint(0, V, (T,), dtype=torch.int32, device="npu")

loss = linear_cross_entropy(hidden, weight, labels, reduction="mean", ignore_index=-100)
# loss.shape: [1], dtype: float32
```
