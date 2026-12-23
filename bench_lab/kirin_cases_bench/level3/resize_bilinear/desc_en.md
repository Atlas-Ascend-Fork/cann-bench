# ResizeBilinear Operator API

## 1. Operator Overview

ResizeBilinear: Single-channel 2D uint8 bilinear scaling, with OpenCV as the benchmark
`cv2.resize(x, (out_w, out_h), interpolation=INTER_LINEAR)` implemented for 8U
 (`modules/imgproc/src/resize.cpp` CV_8U path, 4.x/ 5.x with the same code)**byte-by-byte consistency check (atol= 0)**.

**Development goals**Kirin end-side NPU (AscendC direct-tuning kernel).

**Operator Characteristics**:
- Difficulty level: L3 (ImageResize)
- Three mutually exclusive dispatch paths, each with different rounding rules, must be fully replicated:
  1. Identity (out == in) → Copy (this constraint is excluded for this task)
  2. Precise 2x 2D downsampling (H== 2 * out_h and W== 2 * out_w) → 2x2 box average `y=(a+b+c+d+2)>>2`
  3. General fixed-point bilinear: 11bit coefficient half-even rounding, forced left/right edge weights for horizontal axis (2048, 0),
     Vertical axis only truncates non-zero weights (asymmetric!), combined rounding `>>4` Truncation cannot be omitted
- W can be prime/odd number, tail block handling must follow DataCopyPad/byte-by-byte processing

## 2. Operator Definition

**Acceptance criteria**: The goal is not... `INTER_LINEAR_EXACT`(half-pixel float + point-by-point rounding), nor "any bilinear approximation"
acceptance is byte-by-byte accuracy comparison (atol= 0), must replicate the following fixed-point pipeline, including `>>4` truncation and half-even
Weighting rounding. golden.py has been combined with cv2 and 5.0.0 in 2.5 for ten thousand sets of dimensions (including all combinations of small sizes, exact 2x, prime numbers,
1 pixels, 1080p/4K)

### Dispatch logic (three mutually exclusive paths, must be fully replicated)

1. **Identity** (`out_h == H` And `out_w == W`) → Byte-by-byte copy
   (Identity is excluded from this specification, listed for completeness.)
2. **Precise 2x 2D downsampling** (`H == 2*out_h` And `W == 2*out_w`) → 2x2 box average:

   ```text
   y = (a + b + c + d + 2) >> 2
   ```

   a,b,c,d correspond to 2x2 input block of four pixels (no saturation risk, max `(255*4+2)>>2 = 255`).
   This is OpenCV in `is_area_fast` When iscale==2x2, elevate INTER_LINEAR to a special path of
   `resizeAreaFast` 8U - Rounding and General Path**Different**Omitting this will skew the overall 1.
3. **Others** → General Fixed-Point Bilinear (following algorithm).

### General Fixed-Point Bilinear

Symbols:`in/inH/inW` Input,`out/outH/outW` Output.

**Coordinates**(Horizontal,`d = 0..outW-1`; Vertical same as above,`d = 0..outH-1`):

```text
*scale = in / out (double division)*
*fx = float32 ((d + 0.5) * scale - 0.5) (double calculation then truncated to f32)*
*sx = floor(fx); frac = fx - sx (f32 operation, frac ∈ [0, 1])*
```

Device-equivalent (verified to be bit-for-bit consistent with double→f32 pipeline, recommended integer form):

```text
*N = (2d + 1) * in - out; D = 2 * out (both equal to int32, N can be negative)*
*fx = float32 (N / D) (single f32 division)*
```

**Weights**(11 bit fixed-point, half-even rounding):

```text
w0 = rint((1.0f - frac) * 2048)；w1 = rint(frac * 2048)
```

(Take the nearest even number after f32 multiplication;`w0 + w1 == 2048`)

**Horizontal axis edge**(Asymmetric to vertical axis, devil's details consistent byte by byte):

```text
*sx < 0 → sx = 0, weights forced to (2048, 0) (left edge replicate)*
*sx >= inW - 1 → sx = inW - 1, weights forced to (2048, 0) (right edge replicate)*
```

**Vertical axis [does not] perform the above weight clearing**:`sy` Keep the original values (can be -1 or outH - 1), weights are calculated as originally. `frac`
Line number cropping:

```text
r0 = clip(sy, 0, inH - 1)；r1 = clip(sy + 1, 0, inH - 1)
```

(Two lines can be the same = replicate. Vertical weight splitting affects the lower part.) `>>4` Truncation, clearing will result in incorrect results—must be distinguished from horizontal axes.)

**Two-stage calculation**(All int32, no overflow: intermediate values < 2 ^ 27):

Horizontal pass (for r0 / r1 lines, exact integers, no rounding):

```text
Hr[dx] = S_r[sx[dx]] * w0[dx] + S_r[sx[dx]+1] * w1[dx]
```

Vertical pass (fusion with rounding;`>>4` First truncate the lower 4 bits, which are the root cause of differences between INTER_LINEAR and INTER_LINEAR_EXACT,
Cannot be omitted/modified in rounding):

```text
y = ((b0 * (H0 >> 4)) >> 16 + (b1 * (H1 >> 4)) >> 16 + 2) >> 2
```

(b0 / b1 is the vertical weight, H0 / H1 is the horizontal result of r0 / r1 lines; finally saturated to uint8, mathematically no exceeding of 255.)

## 3. API Specification

### Prototype

```cpp
REG_OP(ResizeBilinear)
.INPUT(x, TensorType({ DT_UINT8 }))
.REQUIRED_ATTR(out_h, AttrValue::INT)
.REQUIRED_ATTR(out_w, AttrValue::INT)
.OUTPUT(y, TensorType({ DT_UINT8 }))
.OP_END()
```

### API signature

```python
signature: resize_bilinear(x: Tensor[H, W], uint8, out_h: int, out_w: int) -> Tensor[out_h, out_w], uint8
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| x | Tensor | Required | Input image, 2D `[H, W]` uint8 |
| out_h | int | Required | Output height |
| out_w | int | Required | Output width |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| y | `[out_h, out_w]` | uint8 | Scaling result |

### Data Types

| Input dtype | Output dtype |
|-----------|-----------|
| uint8 | uint8 |

### Attributes

| Attributes | Type | Range | Description |
|------|------|------|------|
| out_h | int | `[4, 2160]`(Actual values in the example can be seen in cases.yaml / cases.csv) | Output height |
| out_w | int | Same as above | Output width |

### Supported range (shape_range)

`shape_range` If it is a range, the kernel must support all valid shapes within the range, not just a specific typical shape.
After development, multiple shapes and dtype will be tested within the supported range.

```yaml
inputs:
  x:
    ndim: 2
    dims:
      H:
      - 8
      - 2160
      W:
      - 8
      - 3840
    total_elements:
    - 64
    - 8294400
    constraints:
    - (H != out_h) or (W != out_w)
    - H <= 32 * out_h and W <= 32 * out_w
    - out_h <= 8 * H and out_w <= 8 * W
    - out_h * out_w <= 4194304
    - (out_h != 8 or H == 16) and (out_w != 8 or W == 16)
    - (out_h != 32 or H == 64) and (out_w != 32 or W == 64)
    - (out_h != 512 or H == 1024) and (out_w != 512 or W == 1024)
    - (out_h != 1024 or H == 2048) and (out_w != 1024 or W == 2048)
```

Corresponding supported range:
- H ∈ [8,2160], W ∈ [8,3840], total input elements ∈ [64, 8294400]
- out_h / out_w ∈ [4,2160], reduction ≤32x, enlargement ≤8x, out_h * out_w ≤ 4194304
- Boxed anchor points: When out ∈ {8, 32, 512, 1024}, the input must be multiplied by 2 (spec constraints).
- W can be prime/odd number, tail block handling must follow DataCopyPad/byte-by-byte processing

### TilingData contract

```text
size_bytes: 20

struct ResizeBilinearTilingData {
    *uint32_t inHeight; // Input height H*
    *uint32_t inWidth; // Input width W*
    *uint32_t outHeight; // Output height out_h*
    *uint32_t outWidth; // Output width: out_w*
    uint32_t dtype;      // 0 = uint8
};
```

Direct adjustment channel: For each case, the host serializes 20 bytes according to the input shape and attrs (5 × uint32, little-endian), processed in the last
`GM_ADDR tiling` Parameter. The TilingData of the kernel must be consistent with the above structure.

## 4. Accuracy Requirements

| dtype | atol | rtol |
|-------|------|------|
| uint8 | 0.0 | 0.0 |

(Internal derivation); Auxiliary hooks

## 5. Standard Golden Reference

- Reference implementation:`kirin_cases_bench/level3/resize_bilinear/golden.py`(Implementation using Python numpy)
- Contract:`golden(x, out_h=, out_w=)`; Auxiliary hook `output_shape(shape, attrs)` /
  `gen_tiling(shape, attrs, dtype_name)`
- golden.py has been cross-validated byte by byte with cv2 and 5.0.0 under the size of 10,000 groups in 2.5
- The kernel output must be consistent with the golden reference within the atol/rtol range

## 6. Additional Information
