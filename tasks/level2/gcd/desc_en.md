# Gcd Operator API

## 1. Operator Overview

Calculate the greatest common divisor of two integers.

**Main Use Cases**:
- Integer reduction and calculation of simplest fractions
- Array dimension alignment and calculation of common factors in block strategies
- Modulo operations in cryptography and related scenarios to the Euclidean algorithm

**Operator Characteristics**:
- Difficulty level: L2 (Broadcast)
- Dual input, single output, element-wise operation, input supports broadcasting

## 2. Operator Definition

### Formula

$$
y = \gcd(x_1, x_2)
$$

where $\gcd(a, b)$ Representation $a$ and $b$ Greatest common divisor, i.e., the largest positive integer that divides both numbers evenly $a$ and $b$ When $a = b = 0$ When,$\gcd(0, 0) = 0$.

## 3. API Specification

### Prototype

```python
cann_bench.gcd(Tensor x1, Tensor x2) -> Tensor y
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| x1 | Tensor | Required | The 1th input tensor |
| x2 | Tensor | Required | The 2th input tensor |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| y | Broadcasted shape | Consistent with input | Output tensor, greatest common divisor |

### Data Types

| Input dtype | Output dtype |
|-----------|-----------|
| int16 | int16 |
| int32 | int32 |
| int64 | int64 |

### Constraints

- The shapes of the two input tensors must comply with broadcasting rules; the output shape is the broadcasted shape
- The data types of the two input tensors must be the same
- Only integer types are supported (int16, int32, int64)
- Used in Golden implementation `torch.gcd` Direct calculation, output data type consistent with input

### Supported Scope

Supported ranges for each input tensor dimension and parameter:

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `rank`(Number of dimensions of input tensor) | 1 ~ 8 | cases.csv measured 1D to 5D; x1 and x2 can have different ranks, aligned according to broadcasting rules |
| `shape[i]`(Size of each dimension) | 1 ~ 2097152 | cases.csv measured 1 to 1048583; x1 and x2 must have matching dimensions for broadcasting (equal or one of them must be 1) |
| Total number of elements after broadcasting | 1 ~ 2^27 | cases.csv measured up to approximately 67M (8192 × 8192, case 4) |
| Input dtype | int16 / int32 / int64 | x1 / x2 /y must have the same data type; floating-point is not supported |
| `x1`/`x2` Element values (int16) | -32768 ~ 32767 | cases.csv measured to cover the complete range of int16 (case 4) |
| `x1`/`x2` Element values (int32) | -2^31 ~ 2^31-1 | cases.csv measured to cover the complete range of int32 (case 5) |
| `x1`/`x2` Element values (int64) | -2^63 ~ 2^63-1 | cases.csv measured ≤ ±100000 (case 3 / 9 / 20) |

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
PyTorch golden reference implementation of Gcd.

Calculate the greatest common divisor of two integers
Formula: y = gcd(x1, x2)
"""


def gcd(x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
    """
    Calculate the greatest common divisor of two integers

    Formula: y = gcd(x1, x2)

    Args:
        x1: The 1th input tensor
        x2: The 2th input tensor

    Returns:
        Output tensor, the greatest common divisor (dtype matching the input)
    """
    # Parallel implementation of int16 and GCD in NPU has memory/thread synchronization issues
    # Use int32 calculation to avoid inconsistent results of NPU and CPU
    if x1.dtype == torch.int16:
        x1_32 = x1.int()
        x2_32 = x2.int()
        result = torch.gcd(x1_32, x2_32)
        return result.to(torch.int16)

    # There is a bug in NPU's broadcast of GCD; broadcast explicitly before calculation
    x1_bc, x2_bc = torch.broadcast_tensors(x1, x2)
    # CPU torch.gcd overflows on int32 min (-2**31); compute in int64
    # and cast back so results match the mathematically correct value.
    if x1_bc.dtype == torch.int32:
        return torch.gcd(x1_bc.long(), x2_bc.long()).to(torch.int32)
    y = torch.gcd(x1_bc, x2_bc)
    return y
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

x1 = torch.randint(-1000, 1000, (1024, 1024), dtype=torch.int32, device="npu")
x2 = torch.randint(-1000, 1000, (1024, 1024), dtype=torch.int32, device="npu")
y = cann_bench.gcd(x1, x2)

# Broadcasting scenario
x1 = torch.randint(-100, 100, (2048, 512), dtype=torch.int16, device="npu")
x2 = torch.randint(-10, 10, (1, 512), dtype=torch.int16, device="npu")
y = cann_bench.gcd(x1, x2)
```
