# Yuv420ToRgb Operator API

## 1. Operator Overview

Yuv420ToRgb: YUV420 plane (I420/YU12) → RGB interleaved image color transformation, with reference point OpenCV
`cvtColor(src, COLOR_YUV2RGB_I420)` Scalar algorithms (BT.601 limited range, constant ITUR_BT_601_*)
Byte-by-byte replication `cvtYuv42xxp2RGB8`.

**Development goals**Kirin end-side NPU (AscendC direct-tuning kernel).

**Operator Characteristics**:
- Difficulty level: L2 (ImageColorTransform)
- Input is [3H/2, W] uint8 compact buffer: Y plane [H,W] + U plane [H/2,W/2] + V plane [H/2,W/2]
- Output is [H, W, 3] uint8 RGB interleaved
- Pure byte-by-byte precision (atol=0), integer fixed-point algorithm must be used, floating-point approximation is not allowed

## 2. Operator Definition

**Input plane layout**: Input is single `[3H/2, W]` uint8 compact buffer (consistent with OpenCV's I420 single Mat representation):

```text
*Y plane: Byte offset [0, H*W)*
*U plane: Byte offset [H*W, H*W + H*W/4)*
*V plane: Byte offset [H*W + H*W/4, 3 *H*W/2)*
```

Note that plane boundaries are calculated using [byte flat offset], not row number × W——when `H % 4 != 0` Initial offset of the U/V plane
Does not fall on the edge of the line.

**Chromatic upsampling**: 2x2 nearest neighbor (each U/V sample covers the corresponding 2x2 luma block, not bilinear).

**Conversion formula**(BT. 601 limited range, integer fixed-point; intermediate int32 is sufficient, peak value approximately 5.1e8 < 2 ^ 31):

```text
y00 = max(0, Y - 16) * 1220542
R = clip((y00 + 2^19 + 1673527 * (V - 128)) >> 20, 0, 255)
G = clip((y00 + 2^19 - 852492 * (V - 128) - 409993 * (U - 128)) >> 20, 0, 255)
B = clip((y00 + 2^19 + 2116026 * (U - 128)) >> 20, 0, 255)
```

where `>>` Arithmetic right shift (negative numbers are rounded to the nearest negative infinity and then clipped to 0..255, consistent with C++).

> ⚠️ G's U coefficient is **-409993**(-0.391 * 2 ^ 20 rounded precisely; very old versions of OpenCV used -408994 incorrectly,
> a difference of 999 will make the G of ~ 4% pixels deviate from 1 — do not copy old posts).

**Output**[H, W, 3], uint8, RGB - three-channel interleaved configuration (R in the front).

**Acceptance criteria**: Byte-by-byte exact comparison (atol= 0). The above integer fixed-point algorithm must be used; do not use others.
1\. 164 / 1.596 / 0.813 / 0.391 / 2.018 floating-point approximation (there will be ± 1 deviation after rounding).

## 3. API Specification

### Prototype

```cpp
REG_OP(Yuv420ToRgb)
.INPUT(x, TensorType({ DT_UINT8 }))
.OUTPUT(y, TensorType({ DT_UINT8 }))
.OP_END()
```

### API signature

```python
*Signature: yuv420_to_rgb (x: Tensor[3H/2, W], uint8) -> Tensor[H, W, 3], uint8 (RGB interleaved)*
```

### Input Parameters

| Parameter | Type | Default | Description |
|------|------|--------|------|
| x | Tensor | Required | Input tensor, 2D `[3H/2, W]` uint8 compact I420 buffer |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| y | `[H, W, 3]` | uint8 | RGB interleaved output (R first) |

### Data Types

| Input dtype | Output dtype |
|-----------|-----------|
| uint8 | uint8 |

### Attributes

None (`attrs = {}`). Output size derived from input shape:`H = x.shape[0] * 2 // 3`,`W = x.shape[1]`.

### Supported range (shape_range)

`shape_range` If it is a range, the kernel must support all valid shapes within the range, not just a specific typical shape.
After development, multiple shapes and dtype will be tested within the supported range.

```yaml
inputs:
  x:
    ndim: 2
    dims:
      H:
      - 16
      - 1080
      - step 2
      W:
      - 16
      - 1920
      - step 2
    total_elements:
    - 384
    - 3110400
    constraints:
    - H % 2 == 0
    - W % 2 == 0
```

Corresponding supported range:`H∈[16,1080]`(Even),`W∈[16,1920]`(Even), total input elements ∈ [384, 3110400].

> Note: In shape_range `H`/`W` is**Logical image size**(i.e., output) `[H, W, 3]` height and width);
> Physical inputs for cases.yaml / cases.csv `input_shape` is**(Flat buffer concatenated from Y/U/V planes),** `[3H/2, W]`(Flat buffering for Y/U/V plane splicing).
> If H=1080 corresponds to the first dimension of the input... `1080*3//2 = 1620`Do not confuse the two.

### Constraints

- The input must be a single `[3H/2, W]` uint8 buffer (Y/U/V planes concatenated with byte-level flat offset)
- H and W must be even numbers (to ensure U/V planes are of integer size)
- U/V upsampling is done with a 2x2 nearest neighbor, no interpolation used
- Output [H, W, 3] uint8, RGB interlaced (R first)
- Exact byte-by-byte comparison (atol= 0), no floating-point approximations allowed

### TilingData contract

```text
size_bytes: 20

struct Yuv420ToRgbTilingData {
    *uint32_t height; // Output height H (number of input rows = 3H/ 2)*
    *uint32_t width; // Output width W (= number of input columns)*
    *uint32_t ySize; // Number of bytes in Y plane = H*W (= starting flat offset in U plane)*
    *uint32_t uSize; // Number of bytes in U plane = H*W/ 4 (Starting flat offset in V plane = ySize + uSize)*
    uint32_t dtype;    // 0 = uint8
};
```

Direct channel: For each test case of the host, serialize 20 bytes according to the input shape (5 × uint32, little-endian). Pass it to the kernel through the last...
`GM_ADDR tiling` Parameter. The TilingData of the kernel must be consistent with the above structure.

## 4. Accuracy Requirements

| dtype | atol | rtol |
|-------|------|------|
| uint8 | 0.0 | 0.0 |

(Internal derivation); Auxiliary hooks

## 5. Standard Golden Reference

- Reference implementation:`kirin_cases_bench/level2/yuv420_to_rgb/golden.py`(Implementation using Python numpy)
- Contract:`golden(x, **attrs)`(Internally calculated by...) `H = x.shape[0] // 3 * 2` Derivation; auxiliary hook.
  `physical_shapes(dims, attrs)` / `output_shape(shape, attrs)` / `gen_tiling(...)`
- golden.py has been paired with cv2, 4.10, 4.12, and 5.0. `cvtColor(COLOR_YUV2RGB_I420)` Across multiple sizes
  (Including 1080p, H% 4 = 2)
- The kernel output must be consistent with the golden reference within the atol/rtol range
