---
name: op-difficulty-classify
description: "Classifies an operator task as L1 through L4 based on its proto.yaml, golden.py, and cases.yaml files. Trigger words: operator difficulty, difficulty level, operator classification."
---

# Determination of operator difficulty level

Classify an operator task as L1, L2, L3, or L4 using the criteria in cann-bench/tasks/.

---

## 1. Determination process

```text
*Read proto.yaml + golden.py from the task directory*
  ↓
*Extract features (computation mode, number of inputs, number of golden rows, presence of matmul/conv, presence of loops, etc.)*
  ↓
*Match item by item according to the classification standards*
  ↓
*Output the difficulty level*
```

---

## 2. Classification standards

### Level 1 — Basic element operations

| Judgment conditions | Description |
|----------|------|
| Computation mode | Element-by-element mapping, O(N) without cross-element dependencies |
| golden.py | Operations with ≤ 65 rows, 1 ~ 5 steps, usually directly call individual PyTorch API |
| Input tensors | 1 ~ 3, with the same shape (no heterogeneous shapes) |
| Output | Single tensor (or TensorList but each element is independent) |
| matmul/conv | None |
| Explicit loops | None (list comprehension traversal of TensorList does not count) |
| reduction | None or only global norm |
| attrs | 0 ~ 3 of simple scalars |
| Typical categories | Elementwise, MaskPredicate |
| Representative operators | sigmoid, exp, gelu, mish, swi_glu |

### Level 2 — Medium complexity

| Judgment conditions | Description |
|----------|------|
| Computation mode | Includes reduction/indexing operations/normalization, cross-element communication with a fixed pattern |
| golden.py | 31 ~ 159 rows |
| Input tensors | 1 ~ 4 instances, with often heterogeneous shapes (require broadcast/unsqueeze alignment) |
| Output | 1~2 tensor |
| matmul/conv | None |
| Conditional branches | Most operators have (dtype branches, mode branches) |
| reduction | Includes (softmax/norm/mean/argmax/cummin, etc.) |
| Integer dtype | int8/int32/int64 begin to appear |
| attrs | 0 ~ 7 instances, including bool/string/ListInt |
| Typical categories | Normalization, FusedComposite, ScatterUpdate, IndexGather, Broadcast |
| Representative operators | softmax, rms_norm, group_norm, gather, scatter, apply_rotary_pos_emb |

### Level 3 — Compute-intensive / Complex fusion

| Judgment conditions | Description |
|----------|------|
| Computation mode | Includes matmul/conv (compute-intensive), multi-step complex fusion, or dynamic output shape |
| golden.py | 39 ~ 313 rows |
| Input tensors | 1 ~ 8 instances (including optional) |
| Output | 1 ~ 4 tensors (multiple outputs in 43%) |
| matmul/conv | Yes |
| Explicit loops | Some include (grouped matmul, iterative normalization, greedy selection) |
| Mixed precision | Commonly (int8 + fp16 appear simultaneously) |
| attrs | 0 ~ 9 instances |
| Dynamic output | Yes (NMS with an indefinite number of items, length determined by Unique deduplication) |
| Typical categories | Contraction, LayoutTransform, VVFusion, SortSelect |
| Representative operators | conv_2d, grouped_matmul, nms, roi_align, moe_finalize_routing |

### Level 4 — End-to-end model subgraphs

| Judgment conditions | Description |
|----------|------|
| Computation mode | Complete model subgraphs, multiple matmul + sequence dependencies |
| golden.py | 72 ~ 169 rows |
| Input tensors | 3 ~ 9 instances |
| Output | 1~3 tensor |
| matmul | All instances, and multiple times (attention pattern: Q@K^T → softmax → @V) |
| Sequence dependencies | RNN instances sometimes have temporal loops |
| category | All are FusedComposite instances |
| Features | attention / RNN / Multi-stage matmul+quantization pipeline |
| Representative operators | mha, gqa, mla, lstm, gru, sparse_flash_attention |

---

## 3. Decision rules (by priority)

Judge in the following order:**Stop when the first condition is met**:

1. **If there are multiple matmul operations in golden.py that form an attention/ RNN pattern** → **L4**
2. **If there are matmul or conv calls in golden.py** → **L3**
3. **If there is a reduction operation (mean/sum/softmax/norm/argmax) or scatter/gather index operation, or heterogeneous shape inputs requiring broadcast** → **L2**
4. **Others (element-wise mapping, simple activation functions)** → **L1**

**Auxiliary judgment**(For boundary cases):
- If the number of input tensors ≥ 5 → at least L3
- If golden.py ≥ 150 → at least L3
- There is an explicit for/while loop (not a list comprehension) → at least L3
- If the output has a dynamic shape → at least L3
- If the category is Contraction → L3
- If the category is FusedComposite and contains matmul → L3 or L4

---

## 4. Usage method

Given the task directory path, perform the following checks:

```text
*1. Read proto.yaml → obtain category, number of inputs/outputs, attrs*
*2. Read golden.py → count rows, check for matmul/conv/reduction/loops*
*3. Read cases.yaml → check dtype coverage, input_shape dimensions*
*4. Output according to the above criteria*
```

---

## 5. References

- [references/difficulty-standard.html](references/difficulty-standard.html) — Complete classification standard webpage (including detailed classification data for 53 operators)
- Data source: https://gitcode.com/cann/cann-bench repository `tasks/` Catalog (level1 ~ level4, totaling 53 operators), cross-verified by 4 subagents
