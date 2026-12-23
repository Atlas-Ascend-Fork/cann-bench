# LactTttChunk Operator API

## 1. Operator Overview

Forward calculation of Large-Chunk Test-Time Training (LaCT) layers. The TTT (test-time training) sequence layer parameterizes the "memory" as a small neural network (fast weights), and performs online gradient updates using self-supervised loss during the forward process. The key change in LaCT is to expand the update granularity from per-token to large chunks of thousands of tokens: the gradients of all tokens within the block are accumulated together for a single update, transforming the update computation from a series of small matrix-vector operations into a few large matrix multiplications. The fast weights of this operator are per-sample, per-head SwiGLU and MLP. $f_W(x) = W_2\,[\mathrm{SiLU}(W_1 x) \odot (W_3 x)]$This type of layer represents a new direction in long context/long video L2, replacing softmax attention: it has high complexity, and its state capacity (number of fast weight parameters) is much larger than that of linear attention's matrix state. Its forward process consists of alternating "apply (using fast weights to answer queries) + update (closed-form gradient + Muon + normalization)", with strict serialization between blocks and high parallelism within blocks. It is a typical operator that requires careful scheduling to fully utilize computing resources.

This type of layer is a new approach in long context/long video LLM to replace softmax attention: complexity $O(L)$Moreover, its state capacity (the number of fast weight parameters) is much larger than the matrix state of linear attention. Its forward computation consists of alternating "apply (using fast weights to answer queries) + update (closed-form gradient + Muon + normalization)". The operation is strictly serial between blocks and highly parallel within blocks. It is a typical operator that requires careful orchestration to fully utilize computing resources.

**Main Use Cases**:
- Training and prefilling of TTT / fast-weight type long context LLM models with long videos (new perspectives synthesis, autoregressive video diffusion)
- Requires linear complexity sequence modeling with large state capacity (number of fast weight parameters can be several times the hidden dimension)
- Segment-based reasoning where the fast weight state (w*_out) serves as the initial fast weight for the next segment, connected by the framework

**Operator Characteristics**:
- Difficulty level: L5 (FusedComposite)
- Seven inputs (q, k, v, w1, w2, w3, lr) and four outputs (y, w1_out, w2_out, w3_out)
- Fusion of L2 normalization, SwiGLU forward, closed-form backward gradient, optional Muon (Newton–Schulz 5 steps), and per-neuron weight normalization
- `chunk_size` It is part of the operator semantics (each block has its own weight update, and the results vary depending on the number of blocks), different from the block parameters that only constrain the implementation.
- lr > 0 (guaranteed by evaluation value_range), combined with weight normalization, ensures that the fast weight trajectory is bounded, and the values remain stable under any random input.

**Why L5**(About 2 times more difficult than L4/FusedComposite):
- **Correctness ≠ speed**According to the block-by-block formula in § 2, the most straightforward method (even by accumulating gradients token by token within each block) can yield completely accurate results. However, the performance can only be anchored at the naive baseline level (expected score ~ 0.5 level). To approach the hardware lower bound, it is necessary to organize all apply/gradient operations within each block into a stacked matrix multiplication according to the dual form provided in § 2. Additionally, the calculations for apply and update must be streamlined. The required mathematical form (including all closed-form gradients and Muon iteration expressions) has been fully presented and numerically verified in § 2. The challenge lies in the engineering mapping rather than the derivation.
- **Implement the complete specifications.**: The implementation must follow the block division, fast weight update, Muon branch, and precision contract defined in this document. It should not rely on specific configurations of public samples.
- **The state consists of three matrices.**: Fast weight $W_1, W_3 \in \mathbb{R}^{D_h \times D}$,$W_2 \in \mathbb{R}^{D \times D_h}$ Updates are performed per (b, h) and serially across blocks. Muon also performs matrix multiplications with 5 steps. Data residency and dependency management are much more complex than recursive operators for vector states.
- **Strict accuracy constraints**: The fast weight and gradient chain must be saved/accumulated using fp32. For Muon, fp32 is required. (It has been observed that when the overall number of operands in matmul operations decreases by bf16, the error increases by four orders of magnitude, which must not meet the standard. See § 4.)

## 2. Operator Definition

### Mathematical definition (block-by-block updates).

Each (batch, head) is independent. Fast weight function (SwiGLU MLP, without bias):

$$
f_W(x) = W_2\,\big[\mathrm{SiLU}(W_1 x) \odot (W_3 x)\big], \qquad
W_1, W_3 \in \mathbb{R}^{D_h \times D},\; W_2 \in \mathbb{R}^{D \times D_h}
$$

Query/key first undergo L2 normalization (eps added to the norm):

$$
\hat{q}_t = \frac{q_t}{\lVert q_t \rVert_2 + 10^{-6}}, \qquad
\hat{k}_t = \frac{k_t}{\lVert k_t \rVert_2 + 10^{-6}}
$$

Sequences are organized according to `chunk_size` = $C$ Blocking $I_c$,$c = 0, \dots, \lceil L/C \rceil - 1$(Last blocks are based on actual lengths). For each block:

- **apply**:$y_t = f_{W}(\hat{q}_t)$,$t \in I_c$
- **update**: Loss due to the negative inner product of all tokens within the block

  $$
  \mathcal{L} = \sum_{i \in I_c} lr_i \cdot \big(-f_W(\hat{k}_i)^{\mathsf T} v_i\big)
  $$

  Calculate the gradient $g_{W_1}, g_{W_2}, g_{W_3} = \nabla_W \mathcal{L}$(Closed-form formula below), then

  $$
  \Delta = \begin{cases} \mathrm{Muon}(g) & \text{use\_muon=True} \\ g & \text{use\_muon=False} \end{cases}
  \qquad
  W \leftarrow \mathrm{RowL2Normalize}(W - \Delta)
  $$

**In sequence**:`update_first=False`(Default) First apply the weights before entering the block, then update $W^{(c)}$——Causal relationship; $W^{(c+1)}$——Causal relationship;`update_first=True` First update, then apply—visible in the future within the block (bidirectional scenario). Under both sequences**The weight trajectory is the same**Only y is different.

**RowL2Normalize**: Normalize the weight vector of each output neuron using L2 (add epsilon to the norm)——$W_1 / W_3$ Each row follows $D$ Dimension normalization,$W_2$ Each row follows $D_h$ Dimension normalization:

$$
\mathrm{RowL2Normalize}(W)[r, :] = \frac{W[r, :]}{\lVert W[r, :] \rVert_2 + 10^{-6}}
$$

**Muon (Newton–Schulz 5 step zeropower, fp32 calculation)**:

$$
X_0 = \frac{g}{\lVert g \rVert_F + 10^{-7}}
$$

If $g$ If the number of rows exceeds the number of columns, transpose first; iterate 5 times (after the coefficients are calculated) $a = 3.4445,\; b = -4.7750,\; c = 2.0315$):

$$
A = X X^{\mathsf T}, \qquad X \leftarrow a X + (b A + c A^2)\, X
$$

If transposition was performed, transpose back.$\mathrm{Muon}(g)$ Yes $g$ Approximate orthogonalization (singular values converge near 1, measured NS5 results fall within (0.68, 1.14) range, maximum 1.134).

**Output**:$y$ Concatenate each token, as well as the fast weights at the end of the sequence `w1_out` / `w2_out` / `w3_out`(Shape same as input).

### Dual form within the block (mathematical reference)

The following stacked matrix form corresponds to the above definition**Mathematical equivalence**(Numerically verified: Maximum deviation under fp64 is < 1e-12, covers chunk sizes 1 / 8 / 29 / 64, all four combinations of incomplete last block and use_muon × update_first), for direct use in implementation. Within the block, stack as follows $\hat{k}_i$ By row $X \in \mathbb{R}^{C \times D}$,$v_i$ Stacked as $V \in \mathbb{R}^{C \times D}$,$\Lambda = \mathrm{diag}(lr_i)$:

**Closed-form gradient of update**(All are large matrix multiplications + element-wise gates):

$$
H_1 = X W_1^{\mathsf T}, \quad H_3 = X W_3^{\mathsf T}, \quad
U = \mathrm{SiLU}(H_1) \odot H_3 \in \mathbb{R}^{C \times D_h}
$$

$$
\partial\mathrm{Out} = -\Lambda V \in \mathbb{R}^{C \times D}
$$

$$
g_{W_2} = \partial\mathrm{Out}^{\mathsf T}\, U, \qquad
dU = \partial\mathrm{Out}\, W_2
$$

$$
dH_3 = dU \odot \mathrm{SiLU}(H_1), \qquad
dH_1 = dU \odot H_3 \odot \mathrm{SiLU}'(H_1)
$$

$$
g_{W_1} = dH_1^{\mathsf T} X, \qquad g_{W_3} = dH_3^{\mathsf T} X
$$

where $\mathrm{SiLU}(x) = x\,\sigma(x)$,$\mathrm{SiLU}'(x) = \sigma(x)\,\big(1 + x\,(1 - \sigma(x))\big)$,$\sigma$ Sigmoid.

**Stacked form of apply** ($\hat{q}_i$ Stacked as $\hat{Q} \in \mathbb{R}^{C \times D}$):

$$
Y = \big[\mathrm{SiLU}(\hat{Q} W_1^{\mathsf T}) \odot (\hat{Q} W_3^{\mathsf T})\big]\, W_2^{\mathsf T} \in \mathbb{R}^{C \times D}
$$

## 3. API Specification

### Prototype

```python
lact_ttt_chunk(Tensor q, Tensor k, Tensor v, Tensor w1, Tensor w2, Tensor w3, Tensor lr, int chunk_size=2048, bool use_muon=False, bool update_first=False) -> (Tensor y, Tensor w1_out, Tensor w2_out, Tensor w3_out)
```

### Input Parameters

| Parameter | Type | Required | dtype | shape | Description |
|------|------|------|-------|-------|------|
| q | Tensor | Yes | float32/float16/bfloat16 | [B, L, H, D] | Query tensor, L2 normalization along D within the operator |
| k | Tensor | Yes | float32/float16/bfloat16 | [B, L, H, D] | Key tensor, L2 normalization along D within the operator |
| v | Tensor | Yes | float32/float16/bfloat16 | [B, L, H, D] | Value tensor (fast weight update regression target) |
| w1 | Tensor | Yes | float32/float16/bfloat16 | [B, H, Dh, D] | Fast weights W1 (SwiGLU gate branch), independent per sample, per head |
| w2 | Tensor | Yes | float32/float16/bfloat16 | [B, H, D, Dh] | Fast weights W2 (output projection) |
| w3 | Tensor | Yes | float32/float16/bfloat16 | [B, H, Dh, D] | Fast weights W3 (SwiGLU linear branch) |
| lr | Tensor | Yes | float32/float16/bfloat16 | [B, L, H] | Learning rate per token, per head, always positive (evaluation range: [0.001, 0.05]) |
| chunk_size | int | No | - | Scalar | Block size C for TTT, default is 2048;**Affects mathematical results**(Weight update for each block) |
| use_muon | bool | No | - | - | For True, Δ = Muon(g), default is False (Δ = g) |
| update_first | bool | No | - | - | False is apply-then-update (causal, default), True is update-then-apply (bidirectional) |

### Output

| Name | dtype | shape | Description |
|------|-------|-------|------|
| y | Consistent with q | [B, L, H, D] | Output sequence y_t = f_W (q̂_t) |
| w1_out | Consistent with q | [B, H, Dh, D] | Fast weights W1 at the end of the sequence |
| w2_out | Consistent with q | [B, H, D, Dh] | Fast weights W2 at the end of the sequence |
| w3_out | Consistent with q | [B, H, Dh, D] | Fast weights W3 at the end of the sequence |

### Data Types

| q/k/v/w1/w2/w3/lr dtype | Output dtype | Internal calculations. |
|-------------------------|-----------|----------|
| bfloat16 | bfloat16 | fp32 (fast weights fp32 reside here, gradient chain/Muon fp32) |
| float16 | float16 | fp32 |
| float32 | float32 | fp32 |

### Constraints

- The dtype of the seven Tensor inputs must be consistent
- Dimension consistency: q/k/v shape must be exactly the same ([B, L, H, D]); w1 / w3 shapes are consistent ([B, H, Dh, D]); w2 is equivalent to [B, H, D, Dh]; lr is equivalent to [B, L, H]
- The relationship between Dh and D can be any size (evaluation covers Dh>D, Dh=D, Dh<D—corresponding to three branches in Muon: "rows > columns transpose first")
- lr > 0 is guaranteed by the value_range of cases; the operator is not responsible for inputs that violate this agreement
- `chunk_size` Positive integers, no need for integer division by L (the last block is updated based on the actual length). When chunk_size ≥ L, the entire sequence is considered a single block. When chunk_size = 1, it degenerates to a per-token TTT.
- The fast weights and gradient chain are saved/accumulated using fp32. For Muon, fp32 is used throughout (this is a necessary condition for achieving accuracy in low-precision input scenarios, see § 4).
- Output must be contiguous tensors

### Supported Scope

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `B` (batch) | 1 ~ 16 | cases.csv measured for 1 to 4 |
| `L`(Sequence length) | 16 ~ 16384 | cases.csv measured for 2048 to 8192 |
| `H`(Header) | 1 ~ 32 | Measured values of cases.csv are 8 / 16 |
| `D`(Header dimension) | 8 ~ 256 (including prime numbers / non-aligned values) | Public samples can be found in cases.csv; the complete support range is based on this table. |
| `Dh`(Fast weight hidden dimension) | 8 ~ 1024 | cases.csv has been tested with 256 / 512; the complete support range is based on this table. |
| `chunk_size` | ≥ 1 | cases.csv measured against 512/1024/2048 |
| `use_muon` | {True, False} | cases.csv measured to cover both cases |
| `update_first` | {True, False} | cases.csv measured to cover both cases |
| dtype | bfloat16 / float16 / float32 | cases.csv measures coverage of all three types |
| `q` / `k` / `v` / `w1` / `w2` / `w3` Value range. | Typical [-1, 1] | Robustness cases use limited value variants (up to ±6e4, down to a minimal value), all of which are finite real numbers. |
| `lr` Value range. | [0.001, 0.05] | Always positive |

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

**Pass Criteria**(This operator relaxes the threshold):

Fast weight chain in a serial manner between blocks (up to L / chunk_size steps) amplifies errors. The Newton–Schulz iteration of Muon is sensitive to input perturbations. The threshold is determined through measurement by the evaluation framework (Error lower limit for fp32 data path: bf16 MERE ≈ 1e-6 / MARE ≈ 4.4e-2, fp16 MERE ≈ 1.5e-7 / MARE ≈ 9.7e-4, fp32 +muon MERE ≈ 4.8e-6 / Normal range MARE ≈ 2.0e-3):

| Data Types | FLOAT32 | FLOAT16 | BFLOAT16 |
|----------|---------|---------|----------|
| **Pass Threshold** | 0.001 | 0.005 | 0.02 |

When the average relative error MERE < Threshold, and the maximum relative error MARE < 10 * Threshold, it is considered passed. Both the output and gradient are multi-point inner products (there are cancellations). For small range and cancellation scenarios, the evaluation framework provides default standards.**Requirements for compliance:**: The fast weight and gradient chain are saved/accumulated using fp32. For Muon, it is fp32. —— During actual measurement, when the entire matmul operand is reduced to bf16, MERE reaches 1.1e-2, and the judgment for small value domains will definitely fail.

## 5. Standard Golden Code

```python

import torch
from typing import Tuple

"""
PyTorch golden reference implementation of LactTttChunk.

Large-Chunk Test-Time Training（ LaCT)Focus: fast weights are sample by sample, head by head SwiGLU MLP
f_W(x) = W2 [SiLU (W1 x)⊙ (W3 x)], with a sequence of chunk_size slices, all tokens in each block
(k̂, v, lr) One step gradient update for fast weight weight (each (b, h) independently):
    =, k̂ = q, k do along D L2 Normalization (eps) 1e-6 ）
    Loss of block c L_c = Σi∈ I_c} lr_i · (− f_W (−i) T v_i, g = Q _W L_c (W1 / W2/ W3)
    = Muon(g) (use_muon = True, Newton - Schulz 5 Step Zeropower) or g (use_muon = False)
    W ← RowL2Normalize (W) = Δ (does the weight vector of each output neuron) L2 It's all right, eps. 1e-6 ）
    update_first = False: In the block first y_t = f_ W^(c)}(q̂t) Update W^(c+) 1 (causal, apply-then-update)
    update_first = True: Update first and apply again (the future is visible in a block)
Output y = f_W (q̂) token adhesion, and final fast weight w1_out/ w2_out/ w3_out.
Enter the engagement: lr > 0 (guaranteed by value_range); the last piece may be disabled (processed in terms of actual length).
plain golden internal fp32 calculation (bench semantic), output back to dtype;
lact_ttt_chunk_oracle follows the input accuracy (golden_precision = fp64_cpu is the true value of fp64).
"""

# Newton–Schulz 5 steps with zeropower polynomial coefficients (Keller Jordan Muon)
_NS_A, _NS_B, _NS_C = 3.4445, -4.7750, 2.0315
_NS_STEPS = 5


def _row_l2_normalize(w):
    """Normalize the weight vector (last dimension) of each output neuron by L2, add eps to the norm"""
    return w / (w.norm(dim=-1, keepdim=True) + 1e-6)


def _muon_zeropower(g):
    """Muon: Newton–Schulz 5 step zeropower (independent for each matrix in the last two dimensions), returns approximately orthonormalized g"""
    x = g / (g.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    transposed = x.shape[-2] > x.shape[-1]
    if transposed:
        x = x.transpose(-2, -1)  # Ensure rows <= cols, A = X Xᵀ is smaller
    for _ in range(_NS_STEPS):
        a_mat = x @ x.transpose(-2, -1)
        b_mat = _NS_B * a_mat + _NS_C * (a_mat @ a_mat)
        x = _NS_A * x + b_mat @ x
    if transposed:
        x = x.transpose(-2, -1)
    return x


def _lact_ttt_chunk_core(
    q, k, v, w1, w2, w3, lr, chunk_size, use_muon, update_first, compute_dtype
):
    """Core computation: perform block iteration (apply/update) with compute_dtype accuracy, return (y, w1, w2, w3)"""
    Bsz, L, H, D = q.shape

    q_f = q.to(compute_dtype)
    k_f = k.to(compute_dtype)
    # After normalization along D, L2 is converted to [B, H, L, D] for easier batched matmul operations with (b, h).
    q_hat = (q_f / (q_f.norm(dim=-1, keepdim=True) + 1e-6)).permute(0, 2, 1, 3)
    k_hat = (k_f / (k_f.norm(dim=-1, keepdim=True) + 1e-6)).permute(0, 2, 1, 3)
    v_bh = v.to(compute_dtype).permute(0, 2, 1, 3)  # [B, H, L, D]
    lr_bh = lr.to(compute_dtype).permute(0, 2, 1).unsqueeze(-1)  # [B, H, L, 1]
    W1 = w1.to(compute_dtype).clone()  # [B, H, Dh, D]
    W2 = w2.to(compute_dtype).clone()  # [B, H, D, Dh]
    W3 = w3.to(compute_dtype).clone()  # [B, H, Dh, D]

    y = torch.empty(Bsz, H, L, D, dtype=compute_dtype, device=q.device)

    def _apply(s, e):
        # y_t = W2 [SiLU(W1 q̂_t) ⊙ (W3 q̂_t)]，t ∈ [s, e)
        x = q_hat[:, :, s:e]  # [B, H, Lc, D]
        h1 = x @ W1.transpose(-2, -1)  # [B, H, Lc, Dh]
        h3 = x @ W3.transpose(-2, -1)
        u = torch.nn.functional.silu(h1) * h3
        y[:, :, s:e] = u @ W2.transpose(-2, -1)  # [B, H, Lc, D]

    def _update(s, e):
        nonlocal W1, W2, W3
        x = k_hat[:, :, s:e]  # [B, H, Lc, D]
        # Forward: h1 = W1 k̂, h3 = W3 k̂, u = SiLU (h1) ⊙ h3, out = W2 u
        h1 = x @ W1.transpose(-2, -1)  # [B, H, Lc, Dh]
        h3 = x @ W3.transpose(-2, -1)
        sig = torch.sigmoid(h1)
        s1 = h1 * sig  # SiLU(h1)
        u = s1 * h3
        # The closed-form gradient of ℒ = Σ_i lr_i · (−outᵢᵀ vᵢ) is: ∂out = −lr ⊙ v
        d_out = -lr_bh[:, :, s:e] * v_bh[:, :, s:e]  # [B, H, Lc, D]
        d_w2 = d_out.transpose(-2, -1) @ u  # dW2 = Σ ∂out uᵀ   [B, H, D, Dh]
        d_u = d_out @ W2  # du = W2ᵀ ∂out     [B, H, Lc, Dh]
        d_h3 = d_u * s1  # dh3 = du ⊙ SiLU(h1)
        d_h1 = d_u * h3 * (sig * (1.0 + h1 * (1.0 - sig)))  # dh1 = du ⊙ h3 ⊙ SiLU'(h1)
        d_w1 = d_h1.transpose(-2, -1) @ x  # dW1 = Σ dh1 k̂ᵀ    [B, H, Dh, D]
        d_w3 = d_h3.transpose(-2, -1) @ x  # dW3 = Σ dh3 k̂ᵀ    [B, H, Dh, D]
        if use_muon:
            d_w1 = _muon_zeropower(d_w1)
            d_w2 = _muon_zeropower(d_w2)
            d_w3 = _muon_zeropower(d_w3)
        # W ← RowL2Normalize(W − Δ)
        W1 = _row_l2_normalize(W1 - d_w1)
        W2 = _row_l2_normalize(W2 - d_w2)
        W3 = _row_l2_normalize(W3 - d_w3)

    for s in range(0, L, chunk_size):
        e = min(s + chunk_size, L)  # The last block can be incomplete.
        if update_first:
            _update(s, e)
            _apply(s, e)
        else:
            _apply(s, e)
            _update(s, e)

    # The evaluation framework requires contiguous output, which must be entity-ified after permutation.
    return y.permute(0, 2, 1, 3).contiguous(), W1, W2, W3


def lact_ttt_chunk(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w3: torch.Tensor,
    lr: torch.Tensor,
    chunk_size: int = 2048,
    use_muon: bool = False,
    update_first: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Large block LaCT, TTT golden reference (block iteration + closed-form gradient; plain golden = bench: fp32 computation)

    Args:
        q: [B, L, H, D] Query, Calculator Internally Do L2
        k: [B, L, H, D] Key tensor; the operator applies L2 normalization internally
        v: Value of [B, L, H, D] (regression target for fast weight update)
        w1: Fast weight of [B, H, Dh, D], W1 (SwiGLU gate branch)
        w2: Fast weight of [B, H, D, Dh], W2 (output projection)
        w3: [B, H, Dh, D] Fast Weight W3 (SwiGLU Linear Branch)
        lr: [B, L, H] Token-by-Token, Head-by-Head Learning Rate, Constant Positive (Evaluation Range: [0.001, 0.05])
        chunk_size: Block Size C, Sequences Divided into Blocks by C, Last Block Can Be Incomplete
        use_muon: True Time Δ = Muon(g) (Newton–Schulz 5 Step Zero Power), False Time Δ = g
        update_first: False Apply-Then-Update (Causal), True Update-Then-Apply (Visible to Future Within Block)

    Returns:
        y: [B, L, H, D] output sequence, dtype consistent with q
        w1_out/w2_out/w3_out: Fast Weights at the End of the Sequence, Shape Same as Input, dtype Consistent with q
    """
    y, w1_o, w2_o, w3_o = _lact_ttt_chunk_core(
        q,
        k,
        v,
        w1,
        w2,
        w3,
        lr,
        chunk_size,
        use_muon,
        update_first,
        torch.float64 if q.dtype == torch.float64 else torch.float32,
    )
    return y.to(q.dtype), w1_o.to(q.dtype), w2_o.to(q.dtype), w3_o.to(q.dtype)


def lact_ttt_chunk_oracle(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w3: torch.Tensor,
    lr: torch.Tensor,
    chunk_size: int = 2048,
    use_muon: bool = False,
    update_first: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Oracle (g): dtype-agnostic, computation accuracy follows input (fp64_cpu corresponds to fp64 true value), not hard-coded.float()"""
    return _lact_ttt_chunk_core(
        q, k, v, w1, w2, w3, lr, chunk_size, use_muon, update_first, q.dtype
    )


def lact_ttt_chunk_bench(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w3: torch.Tensor,
    lr: torch.Tensor,
    chunk_size: int = 2048,
    use_muon: bool = False,
    update_first: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """FP32 working math for quantized inputs; same output dtype as the API."""
    return lact_ttt_chunk(q, k, v, w1, w2, w3, lr, chunk_size, use_muon, update_first)
```

## 6. Additional Information

### Examples

```python
import torch

B, L, H, D, Dh = 2, 4096, 8, 128, 256

q = torch.randn(B, L, H, D, dtype=torch.bfloat16, device="npu")
k = torch.randn(B, L, H, D, dtype=torch.bfloat16, device="npu")
v = torch.randn(B, L, H, D, dtype=torch.bfloat16, device="npu")
w1 = torch.randn(B, H, Dh, D, dtype=torch.bfloat16, device="npu")
w2 = torch.randn(B, H, D, Dh, dtype=torch.bfloat16, device="npu")
w3 = torch.randn(B, H, Dh, D, dtype=torch.bfloat16, device="npu")
lr = torch.empty(B, L, H, dtype=torch.bfloat16, device="npu").uniform_(0.001, 0.05)

y, w1_out, w2_out, w3_out = lact_ttt_chunk(
    q, k, v, w1, w2, w3, lr, chunk_size=2048, use_muon=True, update_first=False)
# y.shape: [B, L, H, D], w*_out has the same shape as the input fast weights.
```

### References

- Zhang, T. et al. (2026). "Test-Time Training Done Right". ICLR 2026, arXiv: 2505.23884 (Source of this operator: LaCT, large block TTT + SwiGLU fast weights + Muon)
- Sun, Y. et al. (2024). "Learning to (Learning at Test Time): RNNs with Expressive Hidden States". arXiv: 2407.04620 (TTT layer)
- Jordan, K. et al. (2024). "Muon: An optimizer for hidden layers in neural networks" (Newton–Schulz 5 step zeropower and coefficient source)
