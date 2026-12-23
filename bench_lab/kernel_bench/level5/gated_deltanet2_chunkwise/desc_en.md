# GatedDeltaNet2Chunkwise Operator API

## 1. Operator Overview

Gated DeltaNet - 2 (GDN - 2) forward calculation of the linear attention layer. GDN - 2 decouple the scalar write intensity β of Gated DeltaNet into two channel-level gates: an erase gate acting on the key channel (Dk-dimensional) $b_t$ Write gates that act on value channels (Dv dimension) $w_t$And inherits the channel-level attenuation of KDA $\alpha_t = \exp(g_t)$This layer maintains a delta-rule (fast weight error correction) mechanism. $D_k \times D_v$ Each token first decays its old state by channel, then "erases" the old associations in the current key direction, "writes" the new key-value associations, and finally reads them out using the query

This type of layer is the core operator that replaces most of the softmax attention in the new generation of hybrid architectures LLM (Qwen3 -Next / Qwen3. 5, Kimi Linear lineage): the complexity of training and prefilling is reduced from $O(L^2)$ to $O(L)$In long context scenarios, the forward throughput of this layer directly determines the prefilling speed of the entire network, making it a key performance bottleneck of this generation of models

**Main Use Cases**:
- Training and prefilling inference of hybrid linear attention LLM (Qwen3 -Next / Qwen3. 5, Kimi Linear lineage, etc.) / GDN / KDA
- Linear complexity sequence modeling in long context (32k ~ 1M token) scenarios
- Requires streaming/segmented inference that carries segment state (final_state serves as the initial state for the next segment, connected by the framework side)

**Operator Characteristics**:
- Difficulty level: L5 (FusedComposite)
- Six-inputs (q, k, v, erase_gate, write_gate, log_decay) with two outputs (y, final_state)
- Combines L2 normalization, channel-level attenuation, delta-rule erase/write operations with state readout
- erase_gate / write_gate ∈ (0, 1), log_decay ≤ 0 (guaranteed by evaluation value_range), combined with L2 normalization based on k̂ to ensure state updates are contraction mappings, maintaining stable recursive values under any random input

**Why L5**(About 2 times more difficult than L4/FusedComposite):
- **Correctness ≠ speed**: By recursively translating each token according to § 2, a completely correct result can be obtained. However, this approach is fully serial in terms of L, and cannot utilize the matmul unit. Therefore, the performance is limited to the naive baseline (expected score ~ 0.5 level). To approach the hardware lower bound, it is necessary to adopt the blockwise parallel form proposed in § 2. Specifically, within each block, the delta-rule feedback is organized into a lower triangular linear system, and the remaining calculations are all transformed into matmul operations. Serial transmission is only required between blocks. $[H, D_k, D_v]$ State (serial length from $L$ to $L/\text{chunk\_size}$)——And arrange the matmul chain within blocks and the dependencies between blocks in a sequential manner. The necessary mathematical identities have been fully presented and verified numerically in § 2. The challenge lies in the engineering mapping rather than the derivation.
- **Implement specifications rather than overly visible tests**: Hide the specification dimensions that cover public use cases beyond the evaluation set (last block is incomplete, chunk_size = 1 and ≥ L,$D_k \neq D_v$, extreme threshold/attenuation, full prime number dimension, H= 1, etc.), each convention in the token-by-token definition (location of eps, channel of threshold effect, attenuation applied to Dk row) will be individually verified
- **Strict accuracy constraints**Recursive states and delta feedback paths must be saved/accumulated in the format of fp32 (observed intermediate values show an error amplification of three orders of magnitude when reduced to bf16, which is unacceptable. See § 4). For low-precision inputs, it is necessary to manage the precision and layout transformation throughout the process.
- **Many and irregular items**: Dual-channel level gate, channel-level attenuation, two L2 normalizations, state erase/write feedback, two outputs (sequence output + final state). Any incorrect order or broadcast dimension of any of these elements will be captured by the hidden use case.

## 2. Operator Definition

### Mathematical Definition (recursive by token)

Each (batch, head) is independent, with state $S_t \in \mathbb{R}^{D_k \times D_v}$,$S_0 = 0$. $t = 1, \dots, L$:

$$
\hat{q}_t = \frac{q_t}{\lVert q_t \rVert_2 + 10^{-6}}, \qquad
\hat{k}_t = \frac{k_t}{\lVert k_t \rVert_2 + 10^{-6}}
\quad \text{(L2 normalization along } D_k\text{, adding eps to the norm)}
$$

$$
\bar{S}_t = \mathrm{Diag}(\alpha_t)\, S_{t-1}, \qquad \alpha_t = \exp(g_t) \in (0, 1)
\quad \text{(per-channel decay along the } D_k\text{ rows)}
$$

$$
e_t = b_t \odot \hat{k}_t, \qquad
r_t = \bar{S}_t^{\mathsf T} e_t \in \mathbb{R}^{D_v}, \qquad
z_t = w_t \odot v_t
$$

$$
S_t = \bar{S}_t + \hat{k}_t\, (z_t - r_t)^{\mathsf T}, \qquad
o_t = S_t^{\mathsf T} \hat{q}_t \in \mathbb{R}^{D_v}
$$

where $b_t \in (0,1)^{D_k}$ For the erase gate,$w_t \in (0,1)^{D_v}$ For the write gate,$g_t \le 0$ For channel-level logarithmic decay (all three are input to operators). Output $y = [o_1, \dots, o_L]$,`final_state` $= S_L$.

**Exact convention for this operator**:
- L2 normalized eps is added to the norm ($x / (\lVert x \rVert_2 + 10^{-6})$), not added within the square sum
- $\hat{k}$ The normalization ensures $\hat{k}_t^{\mathsf T} e_t = \hat{k}_t^{\mathsf T} (b_t \odot \hat{k}_t) \le 1$The state is updated as a contraction mapping
- Decay $\mathrm{Diag}(\alpha_t)$ Acting on the state $D_k$ Row (key channel), does not act on $D_v$ Column
- `chunk_size` Only constraints the implementation granularity of the kernel,**Does not affect the mathematical result**(Consistent output under any chunk_size)

### Blockwise parallel form (mathematical reference)

The following identity is mathematically equivalent to the above recursive by token**Mathematical equivalence**(Numerically verified: The maximum deviation with respect to token-by-token recursion under fp64 is less than 1e-15. This covers chunk sizes of 1 / 8 / 16 / 37 / 64 and the last block being incomplete.) This is directly used when implementing block-based kernels.

Note $u_t = z_t - r_t$Then the state update is a linear recursion $S_t = \mathrm{Diag}(\alpha_t) S_{t-1} + \hat{k}_t u_t^{\mathsf T}$Just the coefficient $u_t$ Depends on $S_{t-1}$Cut the sequence into blocks of length $C$ (The last block is of actual length). Local subscripts are used within the blocks $i = 1, \dots, C$Enter the state notation $S_{\mathrm{in}}$(The first block is 0), and define the logarithmic decay prefix sum and cumulative decay within the blocks:

$$
\mathrm{cs}_i = \sum_{m \le i} g_m \in \mathbb{R}^{D_k}, \qquad \Gamma_i = \exp(\mathrm{cs}_i)
$$

**(1) Block inner lower triangular system**(First solve all) $u_i$: Replace $S_{i-1}$ Substitute along the block inner expansion $r_i = S_{i-1}^{\mathsf T} (\alpha_i \odot e_i)$, resulting in

$$
u_i = z_i - S_{\mathrm{in}}^{\mathsf T} (\Gamma_i \odot e_i) - \sum_{j < i} M_{ij}\, u_j, \qquad
M_{ij} = \sum_{n=1}^{D_k} e_i[n]\, \hat{k}_j[n]\, \exp\!\big(\mathrm{cs}_i[n] - \mathrm{cs}_j[n]\big)
$$

$M \in \mathbb{R}^{C \times C}$ Strict lower triangular. Matrix form $(I + M)\, U = Z - (E \odot \Gamma)\, S_{\mathrm{in}}$ ($U, Z \in \mathbb{R}^{C \times D_v}$,$E \odot \Gamma \in \mathbb{R}^{C \times D_k}$ Can be solved using forward substitution or lower triangular inverse.

**(2) Block inner output**:

$$
o_i = S_{\mathrm{in}}^{\mathsf T} (\Gamma_i \odot \hat{q}_i) + \sum_{j \le i} G_{ij}\, u_j, \qquad
G_{ij} = \sum_{n=1}^{D_k} \hat{q}_i[n]\, \hat{k}_j[n]\, \exp\!\big(\mathrm{cs}_i[n] - \mathrm{cs}_j[n]\big)
$$

$G \in \mathbb{R}^{C \times C}$ Consists of diagonal lower triangular.

**(3) Block-to-block state transfer**:

$$
S_{\mathrm{out}} = \mathrm{Diag}(\Gamma_C)\, S_{\mathrm{in}} + \sum_{j=1}^{C} \mathrm{Diag}\!\big(\Gamma_C / \Gamma_j\big)\, \hat{k}_j\, u_j^{\mathsf T},
\qquad \Gamma_C / \Gamma_j = \exp(\mathrm{cs}_C - \mathrm{cs}_j)
$$

**Numerical security**: All step decays in the above formula occur at ratio $\exp(\mathrm{cs}_i - \mathrm{cs}_j)$ ($i \ge j$) Each element $\le 1$, without $\Gamma^{-1}$ A type of possible overflow quantity.

## 3. API Specification

### Prototype

```python
gated_deltanet2_chunkwise(Tensor q, Tensor k, Tensor v, Tensor erase_gate, Tensor write_gate, Tensor log_decay, int chunk_size=64) -> (Tensor y, Tensor final_state)
```

### Input Parameters

| Parameter | Type | Required | dtype | shape | Description |
|------|------|------|-------|-------|------|
| q | Tensor | Yes | float32/float16/bfloat16 | [B, L, H, Dk] | Query tensor, operator internally performs L2 normalization along Dk |
| k | Tensor | Yes | float32/float16/bfloat16 | [B, L, H, Dk] | Key tensor, operator internally performs L2 normalization along Dk |
| v | Tensor | Yes | float32/float16/bfloat16 | [B, L, H, Dv] | Value tensor |
| erase_gate | Tensor | Yes | float32/float16/bfloat16 | [B, L, H, Dk] | Channel-level erase gate b_t ∈ (0, 1) (Evaluation range [0.05, 0.95]) |
| write_gate | Tensor | Yes | float32/float16/bfloat16 | [B, L, H, Dv] | Channel-level write gate w_t ∈ (0, 1) (Evaluation range [0.05, 0.95]) |
| log_decay | Tensor | Yes | float32/float16/bfloat16 | [B, L, H, Dk] | Channel-level logarithmic decay g_t ≤ 0 (Evaluation range [-0.5, -0.001]) |
| chunk_size | int | No | - | Scalar | Block size, default 64; only constraints kernel block implementation, does not affect mathematical results |

### Output

| Name | dtype | shape | Description |
|------|-------|-------|------|
| y | Consistent with q | [B, L, H, Dv] | Output sequence |
| final_state | Consistent with q | [B, H, Dk, Dv] | Recursive state at the end of the sequence S_L |

### Data Types

| q/k/v/erase_gate/write_gate/log_decay dtype | Output dtype | Internal calculations. |
|---------------------------------------------|-----------|----------|
| bfloat16 | bfloat16 | fp32 (State and delta feedback path must be saved/accumulated in fp32) |
| float16 | float16 | fp32 |
| float32 | float32 | fp32 |

### Constraints

- The dtype of the six Tensor inputs must be consistent
- Dimension consistency: The shape of q/k/erase_gate/log_decay is completely consistent ([B, L, H, Dk]); the shape of v/write_gate is completely consistent ([B, L, H, Dv]); both groups share B, L, H
- Dk and Dv can be different (Evaluation covers Dk=Dv, Dk<Dv, Dk>Dv)
- erase_gate / write_gate belongs to (0, 1), and log_decay ≤ 0 is guaranteed by cases of value_range; the operator is not responsible for inputs that violate this agreement.
- `chunk_size` It is a positive integer, and there is no need for integer division by L (the last block is processed according to the actual length). When chunk_size ≥ L, it degenerates into a single block; when chunk_size = 1, it degenerates into a per-token approach.
- The recursive state S and the delta feedback path (the calculation of r_t and the backtracking of u_t) are saved/accumulated with fp32 (this is a necessary condition for achieving accuracy standards in low-precision input scenarios, see § 4).
- Output must be contiguous tensors

### Supported Scope

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `B` (batch) | 1 ~ 32 | cases.csv measured for 1 to 8 |
| `L`(Sequence length) | 16 ~ 16384 | cases.csv measured for 512 to 8192 |
| `H`(Header) | 1 ~ 128 | The measured cases.csv / 16 / 32 (Qwen3 -Next / Qwen3. 5 level) |
| `Dk`(Key/Query Header Dimension) | 8 ~ 256 | cases.csv measured against a fixed 128 |
| `Dv`(Value Header Dimension) | 8 ~ 256 | The measured cases.csv is fixed at 128 (hidden cases include Dk ≠ Dv) |
| `chunk_size` | ≥ 1 | In actual measurements, cases.csv corresponds to 32 / 64 / 128. The default value is 64. |
| dtype | bfloat16 / float16 / float32 | cases.csv measures coverage of all three types |
| `q` / `k` / `v` Value range. | [-1, 1] | Regular random range |
| `erase_gate` / `write_gate` Value range. | [0.05, 0.95] | Always within (0, 1) |
| `log_decay` Value range. | [-0.5, -0.001] | Always negative, α = exp(g) ∈ (0.61, 0.999) |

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

Long recursive chains (L is the longest 8192) have errors that accumulate over time, and the summation order of block-based implementation is different from that of naive per-token recursion. The threshold is determined through measurement by the evaluation framework checker (the lower error limit for the fp32 data pathway: bf16 MERE ≈ 1e-6 / MARE ≈ 5.7e-2, fp16 MERE ≈ 1.3e-7 / MARE ≈ 7.0e-3, fp32 MERE ≈ 1.0e-6)

| Data Types | FLOAT32 | FLOAT16 | BFLOAT16 |
|----------|---------|---------|----------|
| **Pass Threshold** | 0.001 | 0.005 | 0.02 |

When the average relative error MERE is less than Threshold, and the maximum relative error MARE is less than 10 * Threshold, it is considered passed. The output is the inner product within Dk (with cancellation present), and the scenario with a small value range and cancellation is handled by the evaluation framework's default criteria.**Requirements for compliance:**The recursive state S and the delta feedback path are saved/accumulated using fp32. In actual measurements, when the intermediate state/feedback values are reduced to bf16, MERE reaches 3e-2, and the small value threshold will inevitably lead to a failure.

## 5. Standard Golden Code

```python
import torch
from typing import Tuple


def _gated_deltanet2_chunkwise_core(q, k, v, erase_gate, write_gate, log_decay, compute_dtype):
    """Core computation: Execute naive token-level recursion with compute_dtype accuracy, returning (y, final_state)."""
    Bsz, L, H, Dk = q.shape
    Dv = v.shape[-1]

    q_f = q.to(compute_dtype)
    k_f = k.to(compute_dtype)
    v_f = v.to(compute_dtype)
    b_f = erase_gate.to(compute_dtype)
    w_f = write_gate.to(compute_dtype)
    g_f = log_decay.to(compute_dtype)

    # Normalize by L2 along Dk (add epsilon to the norm).
    q_hat = q_f / (q_f.norm(dim=-1, keepdim=True) + 1e-6)          # [B, L, H, Dk]
    k_hat = k_f / (k_f.norm(dim=-1, keepdim=True) + 1e-6)          # [B, L, H, Dk]
    alpha = torch.exp(g_f)                                          # The channel-level decay of [B, L, H, Dk] ∈ (0, 1).
    e_all = b_f * k_hat                                             # [B, L, H, Dk] erase vector e_t = b_t ⊙ k̂_t.
    z_all = w_f * v_f                                               # [B, L, H, Dv] write vector z_t = w_t ⊙ v_t.

    S = torch.zeros(Bsz, H, Dk, Dv, dtype=compute_dtype, device=q.device)
    y = torch.empty(Bsz, L, H, Dv, dtype=compute_dtype, device=q.device)
    for t in range(L):
        # S̄_t = Diag(α_t) S_ {t - 1}: Decay channel by Dk.
        S = alpha[:, t].unsqueeze(-1) * S                                          # [B, H, Dk, Dv]
        # r_t = S̄_tᵀ e_t (inner product along Dk).
        r = (S * e_all[:, t].unsqueeze(-1)).sum(dim=-2)                            # [B, H, Dv]
        # S_t = S̄_t + k̂_t (z_t - r_t)ᵀ (outer product [Dk] × [Dv]).
        S = S + k_hat[:, t].unsqueeze(-1) * (z_all[:, t] - r).unsqueeze(-2)        # [B, H, Dk, Dv]
        # o_t = S_t ᵀ q̂_t (inner product along Dk).
        y[:, t] = (S * q_hat[:, t].unsqueeze(-1)).sum(dim=-2)                      # [B, H, Dv]
    return y, S


def gated_deltanet2_chunkwise(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    erase_gate: torch.Tensor,
    write_gate: torch.Tensor,
    log_decay: torch.Tensor,
    chunk_size: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Gated DeltaNet - 2 golden reference (naive token-level recursion; plain golden = bench: fp32 state)

    Args:
        q: [B, L, H, Dk] query, operator internally performs L2 normalization along Dk
        k: [B, L, H, Dk] key, operator internally performs L2 normalization along Dk
        v: [B, L, H, Dv] value
        erase_gate: [B, L, H, Dk] channel-level erase gate b_t ∈ (0, 1) (evaluation range: [0.05, 0.95])
        write_gate: [B, L, H, Dv] channel-level write gate w_t ∈ (0, 1) (evaluation range: [0.05, 0.95])
        log_decay: [B, L, H, Dk] channel-level logarithmic decay, g_t ≤ 0 (evaluation range: [-0.5, -0.001]), α_t = exp(g_t)
        chunk_size: Block size, only applicable to kernel block implementation, no use in Golden's naive recursion

    Returns:
        y: [B, L, H, Dv] output sequence, dtype consistent with q
        final_state: State at the end of the [B, H, Dk, Dv] sequence, S_L, dtype consistent with q
    """
    y, final_state = _gated_deltanet2_chunkwise_core(
        q, k, v, erase_gate, write_gate, log_decay, torch.float32)
    return y.to(q.dtype), final_state.to(q.dtype)


def gated_deltanet2_chunkwise_oracle(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    erase_gate: torch.Tensor,
    write_gate: torch.Tensor,
    log_decay: torch.Tensor,
    chunk_size: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Oracle (g): dtype-agnostic, computation accuracy follows input (fp64_cpu corresponds to fp64 true value), not hard-coded.float()"""
    return _gated_deltanet2_chunkwise_core(q, k, v, erase_gate, write_gate, log_decay, q.dtype)
```

## 6. Additional Information

### Examples

```python
import torch

B, L, H, Dk, Dv = 4, 1024, 16, 128, 128

q = torch.randn(B, L, H, Dk, dtype=torch.bfloat16, device="npu")
k = torch.randn(B, L, H, Dk, dtype=torch.bfloat16, device="npu")
v = torch.randn(B, L, H, Dv, dtype=torch.bfloat16, device="npu")
erase_gate = torch.empty(B, L, H, Dk, dtype=torch.bfloat16, device="npu").uniform_(0.05, 0.95)
write_gate = torch.empty(B, L, H, Dv, dtype=torch.bfloat16, device="npu").uniform_(0.05, 0.95)
log_decay = torch.empty(B, L, H, Dk, dtype=torch.bfloat16, device="npu").uniform_(-0.5, -0.001)

y, final_state = gated_deltanet2_chunkwise(q, k, v, erase_gate, write_gate, log_decay, chunk_size=64)
# y.shape: [B, L, H, Dv]，final_state.shape: [B, H, Dk, Dv]
```

### Degradation relationship.

When $b_t = w_t = \beta \cdot \mathbf{1}$(For scalar gates), this operator degenerates to a gated delta rule in the form of KDA:
$S_t = (I - \beta \hat{k}_t \hat{k}_t^{\mathsf T})\, \mathrm{Diag}(\alpha_t)\, S_{t-1} + \beta \hat{k}_t v_t^{\mathsf T}$(Already numerically verified to be consistent).
Then take $\alpha_t$ When it is a scalar, it degenerates to Gated DeltaNet (GDN - 1).

### References

- Hatamizadeh, A., Choi, J., Kautz, J. (2026). "Gated DeltaNet - 2". arXiv: 2605.22791 (This operator originates from channel-level erase/write dual gates + channel-level attenuation).
- Yang, S., Kautz, J., Hatamizadeh, A. (2025). "Gated Delta Networks: Improving Mamba2 with Delta Rule". ICLR 2025, arXiv:2412.06464
- Yang, S. et al. (2024). "Parallelizing Linear Transformers with the Delta Rule over Sequence Length". NeurIPS, 2024, arXiv: 2406.06484 (A block-based parallel version of the delta rule).
