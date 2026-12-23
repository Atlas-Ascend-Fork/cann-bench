# Add Operator API (Evaluation Pipeline Fixture)

> **Note**: This file defines a fixture for the evaluation pipeline, not a production evaluation target. Use it only to verify the end-to-end benchmark pipeline.

## 1. Operator Overview

Add sums corresponding elements from two input tensors with the same shape.

**Operator Characteristics**:
- Difficulty: L1 (Elementwise)
- Two inputs, one output, elementwise operation. The output shape matches the input shape exactly.

## 2. Operator Definition

### Formula

$$
y = x1 + x2
$$

### API Specification

```python
add(Tensor x1, Tensor x2) -> Tensor y
```

### Data Types

| Input dtype | Output dtype |
|-----------|-----------|
| float16 | float16 |
| float32 | float32 |
| bfloat16 | bfloat16 |
| int32 | int32 |

### Constraints

- The two input shapes must match exactly. Broadcasting is not supported.
- The output shape and dtype match the input shape and dtype exactly.
- No additional attribute parameters.
