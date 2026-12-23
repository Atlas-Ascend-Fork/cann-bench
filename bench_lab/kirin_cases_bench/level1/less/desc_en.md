# Less Operator API

## 1. Operator Overview

Less: Element-wise "less" comparison, outputing a bool value.

**Development goals**Kirin end-side NPU (AscendC direct-tuning kernel).

**Operator Characteristics**:
- Difficulty level: L1 (Elementwise)
- Category: L1 - Elementwise
- Dual input, single output`x1`/`x2` With the same shape and dtype, the output has the same shape as the input.
- The kernel processes the input by flattening it into 1D, with tiling depending only on the total number of elements. `totalLen`

## 2. Operator Definition

Element-by-element comparison:

```text
y[i] = (x1[i] < x2[i])
```

**Constraints**:
- The output shape is exactly the same as the input shape, with no broadcasting.
- No additional attributes.`attrs = {}`)
- The bool output is used within the kernel. `uint8_t` The 0x00/0x01 indicates that the logical type bool is still reflected in the operator prototype and API signature.
- IEEE754 semantics: NaN participates in the comparison result, False;`+0 == -0`; int/uint does not go through float intermediation
- `x1`/`x2` Must have the same shape and dtype; the kernel should process the input by flattening it into 1D.`totalLen = N*M`)

## 3. API Specification

### Prototype

```cpp
REG_OP(Less)
*.INPUT (x1, TensorType ({DT_FLOAT, etc.}))*
*.INPUT (x2, TensorType ({DT_FLOAT, etc.}))*
.OUTPUT(y, TensorType({ DT_BOOL }))
.OP_END()
```

### API signature

```python
*Signature: less(x1: Tensor[..., float32 / etc.], x2: Tensor[..., float32 / etc.]) -> Tensor[..., bool]*
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| x1 | Tensor | Required | Input tensors, supporting ND format |
| x2 | Tensor | Required | Input tensors, supporting ND format |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| y | Same as input x1 | bool | Output tensor, of type bool (uint8 0x00/0x01 within the kernel) |

### Data Types

| Input dtype | Output dtype |
|-----------|-----------|
| float32 | bool |
| float16 | bool |
| int32 | bool |
| int16 | bool |
| int8 | bool |
| uint32 | bool |
| uint16 | bool |
| uint8 | bool |

### Supported range (shape_range)

`shape_range` If it is a range, the kernel must support all valid shapes within the range, not just a specific typical shape.
After development, multiple shapes and dtype will be tested within the supported range.

```yaml
inputs:
  x1:
    ndim: 2
    dims:
      N:
      - 1
      - 256
      M:
      - 1
      - 1024
    total_elements:
    - 1
    - 262144
  x2:
    ndim: 2
    dims:
      N:
      - 1
      - 256
      M:
      - 1
      - 1024
    total_elements:
    - 1
    - 262144
```

Corresponding supported range (cases.csv measured):

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `x1`/`x2` Number of dimensions (ndim) | 2D [N, M] | - |
| `x1` Dimension size | N∈[1,256], M∈[1,1024] | - |
| `x1` Total number of elements | [1, 262144] | - |

Constraint: output shape must be exactly the same as input shape, no broadcasting; no additional attributes.

### TilingData contract

```text
size_bytes: 4

struct LessTilingData {
    *uint32_t totalLen; // Total number of elements after flattening*
};
```

Direct channel: For each test case, the host serializes 4 bytes according to the input shape (little-endian), and passes it to the kernel as the last parameter; `GM_ADDR tiling`
The formal parameters are passed to the kernel.`totalLen = N*M`(Total number of elements after flattening), the TilingData of the kernel must be consistent with the above structure.

## 4. Accuracy Requirements

| dtype | atol | rtol |
|-------|------|------|
| float32 | 0.0 | 0.0 |
| float16 | 0.0 | 0.0 |
| int32 | 0.0 | 0.0 |
| int16 | 0.0 | 0.0 |
| int8 | 0.0 | 0.0 |
| uint32 | 0.0 | 0.0 |
| uint16 | 0.0 | 0.0 |
| uint8 | 0.0 | 0.0 |

All dtype values are compared byte by byte with precision (bool outputs are 0x00/0x01).

## 5. Standard Golden Reference

- Reference implementation:`kirin_cases_bench/level1/less/golden.py`(Implementation using Python numpy)
- Contract:`golden(x1, x2)`; Top-level alias `less(x1, x2, **kw)`; Output uint8 (0/1)
- The kernel output must be consistent with the golden reference within the atol/rtol range

## 6. Additional Information

### Data construction guidelines

`x2` Should be based on `x1` Construction to cover scenarios such as less than/greater than/equal to/IEEE754 boundaries (±0/±Inf/NaN), etc.
