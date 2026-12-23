# CrossEntropyLoss Operator API

## 1. Operator Overview

Calculates cross-entropy loss for classification tasks

**Main Use Cases**:
- Loss function for multi-class tasks (image classification, text classification, etc.)
- Training for next-token prediction in language models
- Supports both hard-label (category indices) and soft-label (probability distribution) modes

**Operator Characteristics**:
- Difficulty level: L2 (NumericalStable)
- Dual-input (logits and target) single-output (loss), involving multiple steps such as softmax, logarithm, and reduction
- Input x is a (N, C) or higher-dimensional logits tensor, target is a (N,) category index or a (N, C) soft-label

## 2. Operator Definition

### Formula

**Basic formula**:

$$
L = -\log\left(\frac{\exp(x_{target})}{\sum_{j}\exp(x_j)}\right)
$$

Equivalent to:

$$
L = -x_{target} + \log\left(\sum_{j}\exp(x_j)\right)
$$

**Weighted formula**:

$$
L = -weight_{target} \cdot \log\left(\frac{\exp(x_{target})}{\sum_{j}\exp(x_j)}\right)
$$

where:
- `reduction='none'` Returns the loss for each sample, with shape of (N,)
- `reduction='mean'` Return the batch average loss (scalar)
- `reduction='sum'` Return the total batch loss (scalar)
- `ignore_index` The specified labels are not included in the loss calculation

## 3. API Specification

### Prototype

```python
cann_bench.cross_entropy_loss(Tensor input, Tensor target, str reduction="mean", int ignore_index=-100) -> Tensor loss
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| input | Tensor | Required | Inputs logits tensor (unsoftmaxed) |
| target | Tensor | Required | Target label index (hard labels) or probability distribution (soft labels) |
| reduction | string | "mean" | Loss aggregation method ('none') \| 'mean' \| 'sum') |
| ignore_index | int | -100 | Indexes of ignored labels (do not affect loss calculation) |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| loss | When reduction='none', the result is (N,); otherwise, it is a scalar | The same as the input. | Loss value |

### Data Types

| x dtype | target dtype | Output dtype |
|---------|-------------|-----------|
| float32 | int32 / int64 | float32 |
| float16 | int32 / int64 | float16 |
| bfloat16 | int32 / int64 | bfloat16 |
| float32 | float32 | float32 |
| float16 | float16 | float16 |
| bfloat16 | bfloat16 | bfloat16 |

### Constraints

- The shape of x is (N, C) or (N, C, d1, d2,...), where N is the batch size and C is the number of categories
- Hard label mode: The shape of target is (N,) or (N, d1, d2,...), with values ranging from [0, C) to category index
- Soft label mode: The shape of target is (N, C), with values representing probability distributions
- `ignore_index` Only effective in hard label mode
- Input x should be the original logits (unsoftmaxed); log_softmax is automatically applied internally
- Attention to numerical stability: The internal implementation should use log-sum-exp technique to avoid overflow
- Special value behavior (consistent with golden): If logits contain NaN, then the corresponding sample loss is NaN; when logits contain +Inf, log-softmax produces Inf−Inf= NaN, where −Inf corresponds to a class probability of 0, which is propagated to IEEE; comparisons are based on NaN == NaN, with Inf matching the same sign.

### Supported Scope

Supported ranges for each input tensor dimension and parameter:

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `N`(Batch size, x's 0 dimension) | 1 ~ 2097152 | cases.csv measured results for 2 ~ 1, 000, 003 |
| `C`(Number of categories, x's 1 dimension) | 2 ~ 16384 | cases.csv measured results for 2 ~ 16, 384 |
| Additional spatial dimensions `d_i`(x's dimension ≥ 2) | 1 ~ 1024 | cases.csv measured for 3 to 1024 |
| `rank(x)`(Number of dimensions in x) | 2 ~ 8 | cases.csv has been tested on dimensions ranging from 2 to 5. |
| `rank(target)` | rank(x) -1 or rank(x) | Hard labels lack C dimension; soft labels are the same as x; all cases.csv are hard labels |
| `reduction` | "none" / "mean" / "sum" | Covers all three types of cases.csv |
| `ignore_index` | Any value of int64 | cases.csv measured against -100 / -1 / 0 / 10 / 50 / 100 |

Constraint: In hard-label mode, the value range for each element of the target is [0, C) or equal to `ignore_index`In soft-label mode, the shape of the target must be exactly the same as x.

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

"""
PyTorch golden reference implementation of CrossEntropyLoss.

Compute cross-entropy loss for classification tasks.

Formula:
    L = -log(exp(x[target]) / sum(exp(x)))
    With weights: L = -weight[target] * log(exp(x[target]) / sum(exp(x)))

Reference for PyTorch and API: torch.nn.CrossEntropyLoss.
    https://pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html

Parameters:
    - input: (N, C) or (N, C, H, W) - logits (without softmax)
    - target: (N,) hard labels or (N, C) soft labels (probability distributions)
    - weight: (C,) Weights for each category (optional)
    - ignore_index: Int, default -100 - label index excluded from the loss
    - reduction: 'none' | 'mean' | 'sum', default 'mean' - loss reduction method
"""


def cross_entropy_loss(
    input: torch.Tensor,
    target: torch.Tensor,
    reduction: str = 'mean',
    ignore_index: int = -100
) -> torch.Tensor:
    """
    Calculate cross-entropy loss

    Args:
        input: Input logits tensor, shape (N, C) or (N, C, d1, d2,...)
           N = batch size, C = number of categories (default for channel_first)
           Note: Input should be logits (without softmax), log_softmax will be applied internally
        target: Target labels
               - Hard labels: shape (N,) or (N, d1, d2,...), values are category indices
               - Soft label: shape (N, C), value represents probability distribution
        reduction: Loss aggregation method
                  'none': Returns the loss for each sample, shape (N,)
                  'mean': Returns the average loss of the batch
                  'sum': Returns the total batch loss
        ignore_index: Ignored label indices
                      When the target is a hard label and the value is ignore_index, the sample is not included in the loss calculation

    Returns:
        Loss value: If reduction='none', returns a tensor of shape (N,)
               Otherwise, returns a scalar tensor

    Examples:
        >>> N, C = 16, 10 # 16 samples, 10 categories
        >>> x = torch.randn(N, C)
        >>> target = torch.randint(0, C, (N,))
        >>> loss = cross_entropy_loss(input, target)
    """
    # The hard-label API requirement for PyTorch and CPU is int64; the operator contract allows int32, so a lossless conversion is performed first.
    target_for_torch = target.to(torch.int64) if target.dtype == torch.int32 else target
    loss = torch.nn.functional.cross_entropy(
        input=input,
        target=target_for_torch,
        reduction=reduction,
        ignore_index=ignore_index
    )

    return loss
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

x = torch.randn(1024, 2048, dtype=torch.float32, device="npu")
target = torch.randint(0, 2048, (1024,), dtype=torch.int64, device="npu")

loss = cann_bench.cross_entropy_loss(x, target, reduction="mean", ignore_index=-100)
loss = cann_bench.cross_entropy_loss(x, target, reduction="sum", ignore_index=-100)
loss = cann_bench.cross_entropy_loss(x, target, reduction="none", ignore_index=-100)
```
