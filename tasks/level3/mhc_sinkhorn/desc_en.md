# MhcSinkhorn Operator API

## 1. Operator Overview

**mHC** (**Manifold-Constrained Hyper-Connections**) Sinkhorn operator, for
`hc_mult × hc_mult` stream mixing matrix `comb` Perform Sinkhorn-Knopp double random projection,
so that it lies on the Birkhoff Polytope manifold (i.e., the set of double random matrices with "row sum = 1 and column sum = 1").
Source: DeepSeek - V4 replaced with mHC mechanism for transformer's standard residual connection——
Expand the residual path into `hc_mult` parallel streams, with constrained `comb` matrix exchanges between streams
Information; when the matrix is constrained on a doubly-stochastic manifold, the signal amplification decreases from V3 × 4 to
~ 1.6 ×, ensuring the stability of 1.6T parameter training (see details) [arXiv:2512.24880](https://arxiv.org/abs/2512.24880)).

**Main Use Cases**:
- DeepSeek - V4 for details). `DeepseekV4HyperConnection` of `comb` Matrix forward projection.
- Any scenario where it is necessary to project a square matrix onto a doubly-stochastic matrix (Birkhoff Polytope).
- Sinkhorn-Knopp iteration solution for soft assignment/soft matching problems.

**Operator Characteristics**:
- Difficulty level: L3 (VVFusion)
- Single input, single output.**Inner dimension of the square matrix.**:`comb: [B, hc_mult, hc_mult]`The two inner dimensions are `hc_mult × hc_mult` hyper-connection mixing square matrices.**DSv4 actually takes `hc_mult=4`**(number of residual paths), the matrix is very small (4 × 4).
- DSv4 production is default. `iter_step=20`
- The algorithm operates in the **linear domain.**First, in the 1 round, perform row-softmax to convert any logits into probability distributions.
  Subsequently, `iter_step - 1` alternate row/column normalization rounds to converge to a doubly-stochastic matrix.

## 2. Operator Definition

### Formula

Let the input be $C \in \mathbb{R}^{B \times \text{hc\_mult} \times \text{hc\_mult}}$and each batch is processed independently.
Denote the row-normalization of one round as $R(\cdot)$and the column-normalization as $C(\cdot)$:

$$
R(M)_{i,j} = \frac{M_{i,j}}{\sum_k M_{i,k} + \epsilon}, \quad
C(M)_{i,j} = \frac{M_{i,j}}{\sum_k M_{k,j} + \epsilon}
$$

The operator performs `iter_step` rounds of iteration.**In the 1 round, row-normalization is implemented using softmax.**(Convert any
real-valued logits into probability distributions to avoid 0/negative numbers disrupting subsequent divisions):

$$
\begin{aligned}
\text{Iter 1:}\quad & C \leftarrow \mathrm{softmax}(C, \text{dim}{=}{-}1) + \epsilon \\
                    & C \leftarrow C / (\text{col\_sum}(C) + \epsilon) \\
\text{Iter 2..iter\_step:}\quad & C \leftarrow R(C) \\
                                & C \leftarrow C(C)
\end{aligned}
$$

### Processing flow

1. **First iteration — softmax + column normalization**(Convert raw input to probability domain):
   - `row_max  = reduce_max(comb, dim=-1)` — Numerical stable shift
   - `comb     = exp(comb - row_max)`
   - `row_sum  = reduce_sum(comb, dim=-1)`
   - `comb     = comb / row_sum + eps` ——Complete row-softmax and add `eps` to prevent 0
   - `col_sum  = reduce_sum(comb, dim=-2)`
   - `comb     = comb / (col_sum + eps)`
2. **Remaining `iter_step - 1` Iterations — Pure linear dual normalization**:
   - `row_sum  = reduce_sum(comb, dim=-1); comb = comb / (row_sum + eps)`
   - `col_sum  = reduce_sum(comb, dim=-2); comb = comb / (col_sum + eps)`
3. Return `comb`(Normalized matrix with the same shape as the input)

> **Difference from log-domain Sinkhorn:**Each iteration of the log-domain scheme is
> `x - logsumexp(x)`performed entirely in the log space, with the final `exp` operation done once; this operator directly
> performs softmax + division iterations in the linear domain, without the need for final exponentiation. Both are mathematically equivalent
> (In the absence of `eps` limits), but the implementation of this operator goes through the linear domain, consistent with DSv4 kernel
> — Accuracy comparison must use linear-domain golden values.

## 3. API Specification

### Prototype

```python
cann_bench.mhc_sinkhorn(Tensor comb, int iter_step=20, float eps=1e-6) -> Tensor comb_out
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| comb | Tensor | Required | Input hyper-connection mixed matrix, shape `[B, hc_mult, hc_mult]`,**The inner two dimensions must be equal**; fp32 only |
| iter_step | int | **20** | Total number of Sinkhorn iterations (1 includes softmax; the rest are pure row/column normalization); `iter_step - 1` Numerical stable terms, add this constant to all division denominators`iter_step ≥ 1` |
| eps | float | 1e-6 | — Exactly the same as the input |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| comb_out | `[B, hc_mult, hc_mult]`— Exactly the same as the input | Same as input comb (fp32) | Dual random matrix after Sinkhorn iteration |

### Data Types

| Input dtype | Output dtype |
|-----------|-----------|
| float32 | float32 |

**Only supports fp32**The core constraints of mHC (projected onto Birkhoff Polytope) are sensitive to numerical precision. The cumulative rounding error after 20 + iterations will cause the dual-random property to be violated under fp16 / bf16 (row_sum drift > 1e-3); the DSv4 actual kernel also runs this operator with fp32, which is consistent with the operator specifications.

### Constraints

- **Input `comb` Must be a 3D tensor**— And the inner two dimensions must be equal`shape[-1] == shape[-2]`), represents a set `hc_mult × hc_mult` Hyper-connection mixed matrix
- **dtype is limited to fp32**: Iteration 20 + the cumulative rounding error of the round is sensitive to low precision; the double random property will be violated for fp16 / bf16, hence it is rejected in the spec.
- `iter_step` is the total number of Sinkhorn iterations`iter_step = 1` Only perform one round of "softmax + column normalize"; DSv4 production by default `20`
- `eps` It must be a non-negative small constant; typical values are 1e-8 to 1e-6 (fp32 does not compromise numerical stability).
- The algorithm operates in the **linear domain.**Perform, the 1 round of row-softmax has a built-in numerical stability shift`exp(x - row_max)`), in subsequent rounds, simply perform division
- The output shape / dtype is exactly the same as the input; no intermediate state is returned.

### Supported Scope

Supported ranges for each input tensor dimension and parameter:

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `B`(dimension: batch/token×layer) | **1 ~ 16384** | cases.csv is measured against 1, 16384, and DSv4 in production; usually equals the number of tokens |
| `hc_mult`(Number of hyper-connections, side length of the matrix) | **2 ~ 16** | **DSv4 actually takes `hc_mult=4`**The matrix itself is very small (`hc_mult × hc_mult`) |
| `iter_step` | **1 ~ 40** | Positive integers; DSv4 defaults to 20, cases.csv covers 1/5/20/40 |
| `eps` | 1e-8 ~ 1e-3 | Non-negative small constants; typical 1e-6 (fp32 as default) |
| dtype | **fp32 only** | See previous section "Data Types" and "Rules and Constraints" for explanation |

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
PyTorch golden reference implementation of MhcSinkhorn (linear-domain Sinkhorn-Knopp).

Matches the projection kernel for the mixing matrix of the hyper-connection stream
in DeepSeek-V4 mHC (Manifold-Constrained Hyper-Connections). In the first round,
apply row-wise softmax to convert raw scores into probabilities numerically stably,
then normalize the columns. For the remaining iter_step - 1 rounds, alternate row
and column normalization so that row and column sums approach 1 (the Birkhoff polytope).

The NPU candidate kernel supports only fp32 input, as specified in the data type section;
cases.csv likewise uses only fp32. The golden implementation does not enforce a dtype:
the harness uses tensors_to_fp64_cpu to promote floating-point inputs to fp64 for a more accurate reference without changing the mathematical result.
"""
def mhc_sinkhorn(
    comb: torch.Tensor, iter_step: int = 20, eps: float = 1e-6
) -> torch.Tensor:
    """
    mHC Sinkhorn — linear-domain doubly-stochastic projection on hc_mult × hc_mult matrices

    Args:
        comb: Input hyper-connection mixing matrix, shape [B, hc_mult, hc_mult], inner dimensions must be equal
        iter_step: Total number of Sinkhorn iterations (≥ 1); DSv4 production defaults to 20
        eps: Numerical stability term, add this constant to the denominator of all divisions

    Returns:
        comb_out: Doubly stochastic matrix with the same shape and dtype as the input
    """
    # First iteration: row-softmax + eps, then column normalization
    # Equivalent to converting raw logits into a row-probability distribution starting point
    row_max = comb.amax(dim=-1, keepdim=True)               # numerically-stable shift
    comb = torch.exp(comb - row_max)
    row_sum = comb.sum(dim=-1, keepdim=True)
    comb = comb / row_sum + eps                              # row-softmax + eps
    col_sum = comb.sum(dim=-2, keepdim=True)
    comb = comb / (col_sum + eps)

    # Subsequent iter_step - 1 rounds: linear-domain row + column normalization
    for _ in range(iter_step - 1):
        row_sum = comb.sum(dim=-1, keepdim=True)
        comb = comb / (row_sum + eps)
        col_sum = comb.sum(dim=-2, keepdim=True)
        comb = comb / (col_sum + eps)

    return comb
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

# DSv4 Typical scenario: B = 1024 tokens, one hc_mult for each token, multiplied by 4 × 4 × 4 matrices (fp32)
comb = torch.randn(1024, 4, 4, dtype=torch.float32, device="npu")
comb_out = cann_bench.mhc_sinkhorn(comb, iter_step=20)

# Single round (only softmax + 1 column normalization)
comb_out = cann_bench.mhc_sinkhorn(comb, iter_step=1)

# Large batch + upper bound iter_step (40 rounds)
comb_large = torch.randn(16384, 4, 4, dtype=torch.float32, device="npu")
comb_out = cann_bench.mhc_sinkhorn(comb_large, iter_step=40)

# Use smaller eps in high-precision scenarios with fp32
comb_out = cann_bench.mhc_sinkhorn(comb, iter_step=20, eps=1e-8)
```

### References

- DeepSeek-V4 mHC paper: [arXiv:2512.24880 — Manifold-Constrained Hyper-Connections](https://arxiv.org/abs/2512.24880)
- Implementation of DeepSeek - V4 HuggingFace `DeepseekV4HyperConnection` Modules `(pre, post, comb)` The triplet is used in the forward pass for this operator's doubly-stochastic projection `comb` doubly-stochastic projection
