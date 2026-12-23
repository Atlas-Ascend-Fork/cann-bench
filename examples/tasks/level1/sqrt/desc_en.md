# Sqrt Operator API (Evaluation Pipeline Fixture)

> **Note**: This file defines a fixture for the evaluation pipeline, not a production evaluation target. Use it only to verify the end-to-end benchmark pipeline.

## 1. Operator Overview

Sqrt computes the square root of each element in the input tensor.

**Operator Characteristics**:
- Difficulty: L1 (Elementwise)
- Single input, single output, elementwise operation. The output shape matches the input shape exactly.

## 2. Operator Definition

### Formula

$$
y = \sqrt{x}
$$

### Special Cases

| Input | Output |
|------|------|
| x = 0 | y = 0 |
| x < 0 | y = NaN |

### API Specification

```python
cann_bench.sqrt(Tensor x) -> Tensor y
```

### Data Types

| Input dtype | Output dtype |
|-----------|-----------|
| float16 | float16 |
| float32 | float32 |

### Constraints

- Use nonnegative inputs for numerical stability.
- The output shape and dtype match the input shape and dtype exactly.
- No additional attribute parameters.
