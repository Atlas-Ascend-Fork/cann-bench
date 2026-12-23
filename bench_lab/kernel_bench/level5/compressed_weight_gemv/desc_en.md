# CompressedWeightGemv Operator API

## 1. Operator Overview

Custom compression of bitstreams**Online decoding and fusion of GEMV**. Logical weight $W \in \mathbb{R}^{N \times K}$ Compressed in a custom format of "2: 4 structured sparsity + int4 grouped quantization": Every continuous 4 positions have exactly 2 non-zero values. The non-zero values are int4 code (4 bit) multiplied by the grouping scale. The non-zero positions are encoded by 4 selecting 2 combinations (≤ 3 bit). The operator performs online decoding within the GEMV data path, calculating the weights only once in compressed form. $y = x W^{\mathsf T} + b$The weight is read only once in compressed form throughout the entire process.

This is the advanced form of decode-bound LLM inference: the latency in the decode phase of GEMV is entirely determined by the number of weight bytes. "2: 4 sparse × int4 quantization" determines the arrangement of logical weight positions for every 4.**The effective payload is compressed to 16 bits.**(Combination of two int4 codes + 3 bit positions + scaled partitions) is approximately 1 / 6 for fp16 dense (64 bits), and fp32 for 1 / 12 dense cases. This evaluation uses int32 as the code stream carrier (with effective bits at low 8 / 3 positions). The actual compressed stream byte count is fp32 for 1 / 2 dense cases; efficient kernels can retain only the effective bytes on-chip, further approaching the lower bound of information density at 1 / 6.

**Format is specification.**This compression format is not a format of any existing instructions or libraries. The code table and bit layout are the complete definitions (§ 2 provides complete, self-contained, numerically verified specifications). The correctness of the implementation depends solely on whether the specifications are followed one by one—this is precisely what serves as the object of hidden use case testing.

**Main Use Cases**:
- Sparse + quantization combined compression for LLM decode inference (single token / small batch GEMV, weight bandwidth is the only bottleneck).
- Limited deployment due to memory constraints: weights are stored in compressed form and cannot be decompressed into dense copies.
- Service scenarios sensitive to decode latency, such as speculative decoding and MoE.

**Operator Characteristics**:
- Difficulty level: L5 (FusedComposite)
- Five inputs (activation + 2 int32 streams + scale + bias) with one output.
- Fusion of nibble extraction, code table decoding, position combination expansion, group inverse quantization, and GEMV accumulation.
- Decoding is precise integer operation, with no numerical fragility; matrix accumulation follows standard fp32 numerical paths.

**Why L5**(About 2 times more difficult than L4/FusedComposite):
- **Correctness ≠ speed**: According to § 2, first decompress packed_w / sparse_sel into dense format. $W$Then call GEMV again —— the result is completely correct, but it is necessary to write + and read back a fp32 dense $W$(4 bytes per position), so total HBM traffic is at least 5 times the compressed stream alone (read 2 compressed bytes per position, write dense 4, and read dense 4). This loses the compressed bandwidth benefit in the decode-bound case and limits performance to the naive baseline (expected score around 0.5). To approach the bandwidth lower bound, decoding must**integrated within the GEMV data path**: The compressed stream is read only once. The nibble/table lookup/scaling operations are performed in the register/on-chip, and then direct multiplication and addition are carried out.
- **Format is specification, implementing the specification rather than passing through visible tests**Code table (value of code 0 → value of −8! If all values are zero, packed_w is not equal to the weight of all zeros), 4 selects 2 combination table, scale group index calculated in absolute columns, int32 only the lower bits are valid for the carrier—each item has corresponding hidden trap cases (all 0/ all 255/all 136 (decoding results in all zeros)/ sel all 0 all 5/single scale group/K not divisible by 4·group_size, etc.)
- **Irregular memory access**: The non-zero positions are determined by the data (sparse_sel drives 4 to select 2 scattering). The gather mode on the active side changes block by block, which is different from the regular dense GEMV template.
- **Unique axes**: A unique combination of bit stream decoding, structured sparsity, block quantization, and GEMV integration within this evaluation set

## 2. Operator Definition

### Compression format (complete specifications, numerically verified)

Note $K_4 = K/4$(Requirements) $4 \mid K$. For each line $n \in [0, N)$, each 4 block $j \in [0, K_4)$(Cover absolute columns) $4j..4j{+}3$):

**(1) Non-zero positions**:`sparse_sel[n, j]` ∈ [0, 5]: Two non-zero positions within the block are specified in the table below $(pos_a, pos_b)$(Ascending order; for 4, select all combinations of 2):

| sparse_sel | 0 | 1 | 2 | 3 | 4 | 5 |
|------------|-----|-----|-----|-----|-----|-----|
| (pos_a, pos_b) | (0,1) | (0,2) | (0,3) | (1,2) | (1,3) | (2,3) |

**(2) Non-zero values**:`packed_w[n, j]` ∈ [0, 255]: (int32 carrier,**Only lower 8 bits are valid**):

- Lower nibble $c_a = \text{packed\_w}[n,j] \mathbin{\&} \text{0xF}$: The first non-zero value$pos_a$ position of int4 code
- Higher nibble $c_b = (\text{packed\_w}[n,j] \gg 4) \mathbin{\&} \text{0xF}$: The second non-zero value$pos_b$ position of int4 code
- code → Value (Offset binary):$\mathrm{val}(c) = c - 8 \in [-8, 7]$

| Code c | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
|------|----|----|----|----|----|----|----|----|---|---|----|----|----|----|----|----|
| Value | −8 | −7 | −6 | −5 | −4 | −3 | −2 | −1 | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |

Note two pitfalls:**Code 0 decoded as −8**(When packed_w is fully 0, $W$ all non-zero positions are $-8 \cdot scale$, not all zeros;**Code 8 decoded as 0**(When packed_w is fully 136 = 0x88, $W$ it is exactly all zeros,$y = bias$).

**(3) Group inverse quantization**:`scales[n, G]`,$G = K/\text{group\_size}$(Requirements) $\text{group\_size} \mid K$ And $4 \mid \text{group\_size}$, therefore no 4 block crosses groups). Absolute columns $k$ scale group index is $\lfloor k / \text{group\_size} \rfloor$.

**(4) Weight reconstruction**(Mathematical definition; efficient implementation does not require explicit materialization $W$):

$$
W[n,\ 4j + pos_a] = (c_a - 8) \cdot \text{scales}[n,\ \lfloor (4j + pos_a)/\text{group\_size} \rfloor]
$$

$$
W[n,\ 4j + pos_b] = (c_b - 8) \cdot \text{scales}[n,\ \lfloor (4j + pos_b)/\text{group\_size} \rfloor]
$$

$$
W[n, k] = 0 \quad (k \notin \{4j+pos_a,\ 4j+pos_b\})
$$

Any random value that satisfies the range `packed_w` / `sparse_sel` is a valid code stream (no cross-input constraints), allowing evaluation to independently generate each input.

### GEMV Calculation

$$
y = x\, W^{\mathsf T} + bias, \qquad y \in \mathbb{R}^{B \times N}
$$

Internal calculation accuracy: Decoded weight values, activations, and accumulations are all performed in fp32 format (bfloat16/float16 input leads to fp32), bias is added using fp32, and the output is cast to the dtype of x. The order of K-dimensional accumulations is not specified (standard floating-point GEMV numerical path, accuracy determined by § 4 thresholds).

## 3. API Specification

### Prototype

```python
compressed_weight_gemv(Tensor x, Tensor packed_w, Tensor sparse_sel, Tensor scales, Tensor bias, int group_size) -> Tensor y
```

### Input Parameters

| Parameter | Type | Required | dtype | shape | Description |
|------|------|------|-------|-------|------|
| x | Tensor | Yes | bfloat16/float16/float32 | [B, K] | Activations: K% 4 == 0 and K% group_size == 0 |
| packed_w | Tensor | Yes | int32 | [N, K/4] | Compressed weight code stream, value taken as [0, 255] (only lower 8 bits are valid, see § 2 code table) |
| sparse_sel | Tensor | Yes | int32 | [N, K/4] | 4 selects 2 position combination encoding, value taken as [0, 5] (see § 2 combination table) |
| scales | Tensor | Yes | float16/float32 | [N, K/group_size] | Group quantization scale; evaluation value taken as [0.001, 0.1] |
| bias | Tensor | Yes | Consistent with x | [N] | Output bias |
| group_size | int | Yes | - | Scalar | Group size: Positive multiples of 4 that are divisible by K, evaluation values include {32, 64, 128} |

### Output

| Name | dtype | shape | Description |
|------|-------|-------|------|
| y | Consistent with x | [B, N] | y = x @ W^T + bias |

### Data Types

| x / bias dtype | scales dtype | Output dtype | Internal calculations. |
|----------------|--------------|-----------|----------|
| bfloat16 | float16 / float32 | bfloat16 | fp32 (Decoded values, multiplication plus addition, bias all taken as fp32) |
| float16 | float16 / float32 | float16 | fp32 |
| float32 | float16 / float32 | float32 | fp32 |

### Constraints

- `bias` The dtype of `x` Consistency;`scales` Either float16 or float32 (Independent of x, evaluation includes cross-combinations)
- Shape consistency:`packed_w` and `sparse_sel` Identical [N, K/4];`scales` The second dimension must equal K/group_size (Verified case by case)
- `packed_w` Value taken as [0, 255],`sparse_sel` Value taken as [0, 5] (Guaranteed by value_range); Inputs exceeding lower 8/ [0,5] are undefined
- K% 4 == 0 and K% group_size == 0;**Not required** K% (4 · group_size) == 0 (Hidden cases cover non-divisible scenarios)
- Decoding must be implemented precisely § 2 code table and combination table (integer operations, no tolerance); GEMV addition must be performed with ≥ fp32 accuracy
- Output must be contiguous tensors
- Memory constraints: Total input tensors for a single case ≤ 2 GB (All cases have been verified individually, with the largest case being approximately 258 MB)

### Supported Scope

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `B` (batch) | 1 ~ 32 | GEMV scenario B is small; cases.csv measured values range from 1 to 16 |
| `N`(Output dimension) | 1 ~ 32768 | cases.csv measured values range from 4096 to 14336 (LLM proj/FFN size), hidden cases include prime numbers N |
| `K`(Reduction dimension) | 32 ~ 16384 | cases.csv measured values range from 4096 to 14336; must be divisible by 4 and group_size |
| `group_size` | {32, 64, 128} | Hidden cases include group_size == K (single group) and K% (4 ·g)!= 0 |
| `x` Value range. | [-1, 1] | Hidden cases include [-8, 8] (fp16), [-100, 100] (fp32), and all zeros |
| `packed_w` / `sparse_sel` Value range. | [0, 255] / [0, 5] | Hidden cases include all 0 / all 255 / all 136 / constant sel |
| `scales` Value range. | [0.001, 0.1] | Hidden cases include all 0 (y == bias) and constant endpoints |
| `bias` Value range. | [-1, 1] | Hidden cases include [-100, 100] and all zeros |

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

**Pass Criteria**(Using default thresholds of the ecosystem, no relaxation):

| Data Types | FLOAT32 | FLOAT16 | BFLOAT16 |
|----------|---------|---------|----------|
| **Pass Threshold** | 2^-13 | 2^-10 | 2^-7 |

If MERE < Threshold and MARE < 10 × Threshold, it is considered passed; small value ranges and elimination positions are handled by the evaluation framework's default standards.

**Threshold feasibility measured**(Repository checker) `kernel_eval.utils.compare.compare_tensors`Plain golden (native): Plain (fp32 data path) vs fp64 oracle, covering LLM size (N 4096 ~ 14336, K 4096 ~ 11008, g 32 / 64 / 128), trap values (bias [-100,100], fp16 x [-8,8]) and x/scales dtype combinations. All sub-groups of 39 configurations pass—bf16 MERE ≈ 1.1e-6 / MARE ≈ 8.0e-3, fp16 MERE ≈ 9.5e-7 / MARE ≈ 1.1e-3, fp32 MERE ≈ 1.7e-6 / MARE ≈ 1.1e-3 (fp32 MARE peaks occur at the cancellation point of the K-dimensional inner product, handled by the default standard). The decoding part involves precise integer operations, with all errors originating from GEMV floating-point accumulation; accumulating with ≥ fp32 precision ensures stable compliance without the need to relax thresholds.

## 5. Standard Golden Code

```python
import torch

# 4 selects 2 position combination table: sel -> (pos_a, pos_b), sorted in ascending order.
_POS_A = (0, 0, 0, 1, 1, 2)
_POS_B = (1, 2, 3, 2, 3, 3)


def _compressed_weight_gemv_core(x, packed_w, sparse_sel, scales, bias, group_size, compute_dtype):
    """Core computation: Integer decoding (table lookup + shift) to reconstruct W, then apply compute_dtype to GEMV"""
    N, KQ = packed_w.shape          # KQ = K/4
    K = KQ * 4
    device = x.device

    x_f = x.to(compute_dtype)                      # [B, K]
    scales_f = scales.to(compute_dtype)            # [N, K/group_size]
    bias_f = bias.to(compute_dtype)                # [N]

    packed = packed_w.long()                       # Only lower 8 bits are valid
    lo = (packed & 0xF) - 8                        # The first non-zero int4 value in [N, K/4] ∈ [-8, 7].
    hi = ((packed >> 4) & 0xF) - 8                 # The second non-zero int4 value in [N, K/4] ∈ [-8, 7].

    sel = sparse_sel.long()                        # [N, K/4] ∈ [0, 5]
    pos_a = torch.tensor(_POS_A, dtype=torch.long, device=device)[sel]   # [N, K/4]
    pos_b = torch.tensor(_POS_B, dtype=torch.long, device=device)[sel]   # [N, K/4]
    base = torch.arange(KQ, device=device, dtype=torch.long).unsqueeze(0) * 4   # [1, K/4]
    col_a = base + pos_a                           # [N, K/4] Absolute column 4j+ pos_a
    col_b = base + pos_b                           # [N, K/4] Absolute column 4j+ pos_b

    # Scale group index = Absolute column // group_size (4 | group_size, two non-zero values in the same group, still taken column by column according to the definition).
    sc_a = torch.gather(scales_f, 1, col_a // group_size)   # [N, K/4]
    sc_b = torch.gather(scales_f, 1, col_b // group_size)   # [N, K/4]

    w = torch.zeros(N, K, dtype=compute_dtype, device=device)
    w.scatter_(1, col_a, lo.to(compute_dtype) * sc_a)
    w.scatter_(1, col_b, hi.to(compute_dtype) * sc_b)

    y = x_f @ w.t() + bias_f                       # [B, N]
    return y


def compressed_weight_gemv(
    x: torch.Tensor,
    packed_w: torch.Tensor,
    sparse_sel: torch.Tensor,
    scales: torch.Tensor,
    bias: torch.Tensor,
    group_size: int,
) -> torch.Tensor:
    """
    Compression weights decoded online, fused with GEMV golden reference (plain golden = bench: internal fp32 calculation)

    Args:
        x: Activation of [B, K], bfloat16 / float16 / float32, K% 4 == 0 and K% group_size == 0
        packed_w: [N, K/4] int32, value taken as [0, 255]: low/high nibbles = two non-zero int4 codes within the block (code c → value c - 8)
        sparse_sel: [N, K/4], int32, Value: [0, 5]; Option: 4 or 2 for non-zero position combination
            （0→(0,1) 1→(0,2) 2→(0,3) 3→(1,2) 4→(1,3) 5→(2,3)）
        scales: [N, K/group_size], float16 / float32, Group quantization scale
        bias: [N], dtype consistent with x
        group_size: Group size (a positive multiple of 4 and divisible by K; evaluation takes {32, 64, 128})

    Returns:
        y: [B, N] = x @ W^T + bias, dtype consistent with x
    """
    y = _compressed_weight_gemv_core(
        x, packed_w, sparse_sel, scales, bias, group_size, torch.float32)
    return y.to(x.dtype)


def compressed_weight_gemv_oracle(
    x: torch.Tensor,
    packed_w: torch.Tensor,
    sparse_sel: torch.Tensor,
    scales: torch.Tensor,
    bias: torch.Tensor,
    group_size: int,
) -> torch.Tensor:
    """Oracle (g): dtype-agnostic, calculation accuracy follows input (equivalent to fp64 under fp64_cpu), not hard-coded as.float()"""
    return _compressed_weight_gemv_core(
        x, packed_w, sparse_sel, scales, bias, group_size, x.dtype)
```

## 6. Additional Information

### Examples

```python
import torch

B, N, K, group_size = 1, 11008, 4096, 128

x = torch.randn(B, K, dtype=torch.bfloat16, device="npu")
packed_w = torch.randint(0, 256, (N, K // 4), dtype=torch.int32, device="npu")
sparse_sel = torch.randint(0, 6, (N, K // 4), dtype=torch.int32, device="npu")
scales = torch.empty(N, K // group_size, dtype=torch.float16, device="npu").uniform_(0.001, 0.1)
bias = torch.randn(N, dtype=torch.bfloat16, device="npu")

y = compressed_weight_gemv(x, packed_w, sparse_sel, scales, bias, group_size)
# y.shape: [B, N]
```

### Properties (can be used for self-checking, all have been numerically verified).

- `packed_w` All 0 → Each non-zero position has a value. $-8 \cdot scale$ (**No**All zeros have weight); All 136 (0x88) → $W$ it is exactly all zeros,$y == bias$; All 255 (0xFF) → Both of the two non-zero values are $+7 \cdot scale$
- `scales` Entire 0 or `x` Entire 0 → $y == bias$(Exact bit-for-bit)
- Exchange `packed_w` The high and low nibbles ⟺ Exchange the decoded values at two non-zero positions within the block (sparse_sel unchanged)
- Independent element-wise decoders (Python loop to reconstruct the code table) $W$+ The maximum relative deviation of fp64 matmul with the golden oracle < 1e-12 (measured as 0)

### Payload and carrier

Effective information for every 4 logical weight positions: 8 bits (two int4 codes) + 3 bits (4 selects 2 combination, stored as [0,5] integers) + Group scale dilution (16 / group_size ~ 4 positions, 0.5 ~ 2 bits), totaling approximately 12 ~ 13 bits, which is approximately fp16 dense 64 bits of 1 / 5 ~ 1 / 6. The evaluation carrier is int32 (lowest significance), the actual number of bytes in the compressed stream = 2 bytes/position (packed_w 1 + sparse_sel 1, counted by effective bytes), which is a dense fp32 / 1 / 2; the HBM traffic of the naive "decompression to dense fp32 and then GEMV" method is ≥ 5 times that of the fusion implementation (read compressed + write dense + read dense).

### References

- Mishra, A. et al. (2021). "Accelerating Sparse Deep Neural Networks". arXiv: 2104.08378 (2: Source of 4 structured sparse format)
- Frantar, E., Alistarh, D. (2023). "SparseGPT: Massive Language Models Can Be Accurately Pruned in One-Shot". ICML, 2023, arXiv: 2301.00774 (LLM, 2: 4 Sparsification)
- Frantar, E. et al. (2023). "GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers". ICLR, 2023, arXiv: 2210.17323 (int4: Group Quantization and group_size: Assigned Source)
- Lin, J. et al. (2024). "AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration". MLSys, 2024 (Engineering Background of Decode-bound Weight Bandwidth Bottleneck)
