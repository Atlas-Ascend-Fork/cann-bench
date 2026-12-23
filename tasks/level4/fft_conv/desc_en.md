# FftConv Operator API

## 1. Operator Overview

Hyena long convolution operator: performs an implicit filter on each channel, equal in length to the sequence**Causal Global Linear Convolution**By superimposing channel-by-channel residual gating. This is the core operator in Hyena / H3 / Long Conv LM that replaces attention—direct time-domain convolution has a complexity of O(D·L²), and practical implementation must follow the FFT path:`y = irfft(rfft(u, 2L) ⊙ rfft(k, 2L))[..., :L] + u ⊙ bias`The complexity is reduced to O(D·L·logL). By setting the length of FFT to 2L with zero padding, the first L points of the cyclic convolution are strictly consistent with causal linear convolution (to avoid cyclic aliasing).

**Main Use Cases**:
- Hyena / StripedHyena, H3 have token mixing layers for long sequences (8k ~ 100k+)
- In modeling ultra-long sequences (8k ~ 100k+), attention is replaced by quadratic complexity.
- Global convolution backbone for genomic (HyenaDNA), audio long sequences tasks

**Operator Characteristics**:
- Difficulty level: L4 (FusedComposite)
- Three-input (u, k_filter, bias) single-output (y)
- Combining rfft × 2, complex point-wise multiplication in frequency domain, irfft, truncation, and residual gating
- Only supports float32: FFT butterfly operations are sensitive to accuracy, errors in bf16/fp16 amplify with logL levels, not practical; kernel internally uses mixed basis fp32 butterfly data flow

**Why L5**(About 2 times more difficult than L4/FusedComposite):
- **NPU has no native FFT**: CANN / AscendC provide no FFT primitive. The kernel must implement mixed-radix butterflies (radix-2/radix-4; non-powers of 2 also require radix-3 / 5 or Bluestein). Each step of the L4 fused operator can use a CUBE / VEC primitive, but the core computation of this operator must be implemented from scratch.
- **Pack/unpack for real-number FFT**: Utilize the conjugate symmetry of real sequences to split the real number FFT into complex numbers FFT (r2c pack, c2r unpack). This involves delicate transformations of mirror indices and conjugate combinations. Failing to perform any one of these steps will result in errors only at certain frequency points, making it difficult to locate the issue.
- **Bit reverse permutation and memory access layout**: The bit-reversal arrangement between butterfly levels is a pure memory access permutation. It needs to be designed in conjunction with the UB bank and continuous transfer granularity. Otherwise, the memory access will be completely chaotic.
- **Multi-level stream fusion**: Forward transformation (for u and k_filter paths) → Pointwise multiplication of complex numbers → Inverse transformation → Truncation + residual gating. The entire process is seamlessly connected on-chip. The strategy for storing and slicing tensors in the intermediate frequency domain (complex numbers, 2L in length) is complex.
- **Deep iteration levels**When L = 16384, log2 (2L) = 15 level butterfly. The rounding error accumulates step by step, and the precision control (full range of fp32, precision of twiddle factor) is a design constraint in itself.

## 2. Operator Definition

### Formula

Causal linear convolution + residual gating (defined in time domain, i.e., operator semantics):

$$
y[b, d, t] = \sum_{\tau=0}^{t} u[b, d, t-\tau] \cdot k[d, \tau] + u[b, d, t] \cdot \text{bias}[d]
$$

Equivalent forms of FFT (actual calculation paths of Golden and kernel):

$$
y = \text{irfft}\big(\text{rfft}(u, 2L) \odot \text{rfft}(k, 2L)\big)[\ldots, :L] + u \odot \text{bias}
$$

### Substeps of calculation

1. **Zero-padding of positive transformation**:$U = \text{rfft}(u, n=2L)$,$K = \text{rfft}(k, n=2L)$, output complex spectrum `[..., L+1]`(Real FFT only requires half-spectrum)
2. **Pointwise complex multiplication in frequency domain**:$Y_{freq}[b, d, f] = U[b, d, f] \cdot K[d, f]$(K broadcast along the batch)
3. **Inverse transformation and truncation**:$y_{conv} = \text{irfft}(Y_{freq}, n=2L)[\ldots, :L]$——Zero-padding to 2L ensures that the first L points are equal to causal linear convolution (no circular aliasing)
4. **Residual gating**:$y = y_{conv} + u \odot \text{bias}$(Bias broadcast per channel)

### Why must the length of FFT be 2L?

Circular convolution of length n mixes in $t < L$ the "looping" term; taking $\tau > t$ "Backward" term; take $n \ge 2L - 1$ the looping term entirely falls at the tail L points. Trimming the first L points results in an exact equivalent to causal linear convolution. This operator is fixed $n = 2L$(For powers L that are not 2, they are also taken $n = 2L$, processed by mixed basis decomposition).

## 3. API Specification

### Prototype

```python
fft_conv(Tensor u, Tensor k_filter, Tensor bias) -> Tensor y
```

### Input Parameters

| Parameter | Type | Required | dtype | shape | Description |
|------|------|------|-------|-------|------|
| u | Tensor | Yes | float32 | [B, D, L] | Input sequence (channel priority layout) |
| k_filter | Tensor | Yes | float32 | [D, L] | Global time-domain filter (each channel has an implicit convolution kernel of length L, broadcast along the batch) |
| bias | Tensor | Yes | float32 | [D] | Residual gating coefficients (per channel) |

### Output

| Name | dtype | shape | Description |
|------|-------|-------|------|
| y | float32 | [B, D, L] | Causal Global Convolution Output |

### Data Types

| u/k_filter/bias dtype | Output dtype | Internal calculations. |
|-----------------------|-----------|----------|
| float32 | float32 | fp32 (Including complex frequency domain, equivalent to complex64) |

Only float32 is supported: FFT butterfly cascades are sensitive to rounding errors (when L = 16384, 15 level butterfly); bf16/fp16 have no practical use for inputs.

### Constraints

- The channel dimension D and sequence dimension L of u must be consistent with those of k_filter; the bias length must equal D.
- The length of FFT is fixed as n = 2L; when L is a power of 2, pure radix-based methods like 2/4 can be used; for non-power of 2 L (e.g., 1500, 2L = 3000 = 2³·3·5³), mixed basis decomposition or Bluestein algorithm is required.
- The semantics of convolution are as follows:**Causal**Linear convolution (output t depends only on positions ≤ t of input), equivalent to `conv1d(padding=L-1)` Taking the last L points
- The three inputs are independent of each other; any random input is valid (no implicit contract).

### Supported Scope

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `B` (batch) | 1 ~ 32 | cases.csv measured for 1 to 8 |
| `D`(Number of channels / d_model) | 64 ~ 4096 | Measured results of cases.csv vs. 768 (Hyena-small)/2048 (Hyena-1.3B) |
| `L`(Sequence length) | 512 ~ 32768 | Measured results of cases.csv vs. 1024/2048/8192/16384 (powers of 2) and 1500/3000 (non-power of 2, mixed basis) |
| dtype | float32 | Unique support |
| Input value range | Typical [-1, 1] | Robustness case uses limited variants: value as low as [-1e-4, 1e-4], as high as [-1e4, 1e4], includes comparison per input scale (e.g., u normal / k slightly higher); all values are finite real numbers |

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

The order of summation of the mixed basis butterfly of kernel and Golden (torch.fft, pocketfft backend) differs significantly; the output is the sum of L random products per point (element-level cancellation is inevitable), which is moderately relaxed compared to ecological standards:

| Data Types | FLOAT32 |
|----------|---------|
| **Pass Threshold** | 0.001 |

When the average relative error of MERE < Threshold, and the maximum relative error of MARE < 10*Threshold, it is considered passed. Outputs may have zero crossing points, and scenarios with small values and cancellation are handled by the evaluation framework's default standards.

## 5. Standard Golden Code

```python
import torch


def _fft_conv_core(u, k_filter, bias, compute_dtype):
    """Core calculation: execute rfft with compute_dtype accuracy → point-to-point multiplication in frequency domain → irfft → residual gating."""
    L = u.shape[-1]
    n = 2 * L  # Fill zeros to 2L to avoid cyclic aliasing

    u_f = u.to(compute_dtype)
    k_f = k_filter.to(compute_dtype)

    u_freq = torch.fft.rfft(u_f, n=n)                     # [B, D, L+1] complex
    k_freq = torch.fft.rfft(k_f, n=n)                     # [D, L+1] complex
    y = torch.fft.irfft(u_freq * k_freq, n=n)[..., :L]    # frequency-domain pointwise complex multiplication + iFFT, retaining the first L points

    y = y + u_f * bias.to(compute_dtype).view(1, -1, 1)   # Residual gating
    return y


def fft_conv(
    u: torch.Tensor,
    k_filter: torch.Tensor,
    bias: torch.Tensor,
) -> torch.Tensor:
    """
    Hyena long convolution golden reference (plain golden = bench: fp32 calculation)

    Args:
        u: [B, D, L] input sequence (channel-first layout)
        k_filter: [D, L] time-domain global filter (implicit convolution kernel of length L per channel)
        bias: [D] residual gating coefficients (per channel)

    Returns:
        y: [B, D, L] causal global convolution output, dtype consistent with u (float32)
    """
    y = _fft_conv_core(u, k_filter, bias, torch.float32)
    return y.to(u.dtype)


def fft_conv_oracle(
    u: torch.Tensor,
    k_filter: torch.Tensor,
    bias: torch.Tensor,
) -> torch.Tensor:
    """Oracle (g): dtype-agnostic, computation accuracy follows input (fp64_cpu corresponds to fp64 true value), not hard-coded.float()"""
    return _fft_conv_core(u, k_filter, bias, u.dtype)
```

## 6. Additional Information

### Examples

```python
import torch

B, D, L = 4, 768, 2048

u = torch.randn(B, D, L, dtype=torch.float32, device="npu")
k_filter = torch.randn(D, L, dtype=torch.float32, device="npu")
bias = torch.randn(D, dtype=torch.float32, device="npu")

y = fft_conv(u, k_filter, bias)
# y.shape: [B, D, L]
```

### Equivalence to direct convolution in time domain

Available for small-scale cases `torch.nn.functional.conv1d` Cross-validation (causal convolution = flipped kernel + left padding L- 1):

```python
import torch.nn.functional as F

y_ref = F.conv1d(F.pad(u, (L - 1, 0)).reshape(1, B * D, -1),
                 k_filter.flip(-1).repeat(B, 1).unsqueeze(1),
                 groups=B * D).reshape(B, D, L) + u * bias.view(1, -1, 1)
# y_ref ≈ fft_conv (u, k_filter, bias), fp32 consistent within tolerance
```

### References

- Poli, M. et al. (2023). "Hyena Hierarchy: Towards Larger Convolutional Language Models". ICML 2023
- Fu, D. et al. (2023). "Hungry Hungry Hippos: Towards Language Modeling with State Space Models". ICLR 2023 (H3, FFT convolution path)
