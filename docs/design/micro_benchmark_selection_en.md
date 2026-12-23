# CANN - Bench Micro-Benchmark Selection Strategy Explanation

> Updates for the next version of 60 item set and 16 item micro selection can be found here [2026 - 09 - 24 List and Name Migration](next_suite_20260924_en.md) The selection strategy and historical list of the original 53 version are retained. This does not indicate that the new version of the configuration has been adopted.

> Version: v1. 0 | Date: 2026 - 06 - 05 | Status: Finalized

---

## Background of 1

CANN - Bench's current evaluation set includes **53 operators**Distributed across 4 difficulty levels:

| Level | Quantity | Meaning | Typical features |
|-------|------|------|----------|
| L1 | 8 | Single-core primitive operators | Element-wise activation, TensorList batch operations |
| L2 | 16 | Dual-core composite operators | Normalization, optimizer, indexing, quantization |
| L3 | 21 | Multi-core fusion operators | Convolution, MoE, quantization fusion, sorting, detection |
| L4 | 8 | Whole-image level operators | Attention variants, RNN, MoE full fusion |

Evaluating 53 operators individually takes a long time, which is not conducive to rapid regression verification and incremental development iterations. This document defines a **Micro-Benchmark subset**(16 operators), which significantly reduces the evaluation time while maintaining evaluation coverage.

---

## Selection criteria for 2

| Target | Priority | Description |
|------|--------|------|
| **Full coverage of all computing paradigms** | P0 | Each computing paradigm must have at least 1 representative operators, with no omissions |
| **Zero overlap between paradigms** | P0 | No two selected operators belong to the same computing paradigm, and cannot be decomposed into combinations of existing paradigms |
| **Hot path representatives** | P1 | Priority is given to selecting operators on the hot paths for LLM/MoE reasoning |
| **Full coverage of hardware pathways** | P1 | Each NPU hardware execution pathway (vector core, float Cube core, INT8 Cube core, reduction engine, DMA) must have at least 1 operators for evaluation |
| **Level Proportionality** | P1 | The deviation of the quota proportion for each Level compared to the original proportion shall be ≤ ± 10% |
| **Category Proportionality** | P1 | The deviation of the proportion of each functional category (quantization, normalization, attention, etc.) compared to the original proportion shall be ≤ ± 2 × |
| **Evaluation Narrative** | P2 | There should be a comparable evaluation chain among the selected operators, capable of answering key questions such as "integration benefits" and "quantitative closed-loop" |

> **v2. 0 added**: The requirement of "zero paradigm overlap" has been tightened up—not only do the paradigm names differ, but the core calculations cannot be decomposed into combinations of existing paradigms. This is the fundamental reason why mha, gqa, and sfa were removed.
>
> **v3. 0 added**: Added the constraint of "category proportionality" to prevent a certain functional category (such as quantization) from occupying too many quotas. The proportion of quantization-related operators in the original set is 9.4% (5 / 53). The selection ratio should not exceed 2 × that is 18.75% (3 / 16).

---

## 3 Paradigm Classification System

The 53 operators are divided into **38 types of sub-paradigms**:

| Paradigm Number | Paradigm Name | Hardware Stress Points | All Operators |
|----------|----------|------------|----------|
| P1 | Element-wise Activation (Single Input) | Vector Kernel Single Stream | exp, gelu, mish, sigmoid |
| P2 | Gating Activation (Multiple Inputs/Splitting) | Vector Kernel Multi-Stream + Splitting | swi_glu, masked_scale |
| P3 | TensorList Batch Scheduling | Batch Kernel Emission Engine | foreach_addcdiv_scalar, foreach_norm |
| P4 | Simple Reduction → Normalization | Reduction Engine + Vector Kernel Division | rms_norm, group_norm |
| P5 | Complex Reduction → Normalization | Reduction Engine (max+sum) + Vector Kernel exp+Division | softmax |
| P6 | Rotational Position Encoding | Vector Kernel Trigonometric Functions + Complex Rotation | apply_rotary_pos_emb |
| P7 | Optimizer with multiple input composites | High IO throughput + multi-tensor dependencies | apply_adam_w |
| P8 | Per-token dynamic quantization | Reduction engine (per-token max) + type conversion | dynamic_quant |
| P9 | Random index read (scatter-read) | DMA discontinuous reading | gather |
| P10 | Random index write (scatter-write) | DMA discontinuous writing + conflict handling | scatter |
| P11 | Batch float Cube kernel scheduling | Float Cube kernel parallel processing of small matrices | grouped_matmul |
| P12 | Inverse quantization → activation → quantization fusion | Intermediate precision conversion + variable elimination | dequant_swiglu_quant |
| P13 | Add+Norm+Quant three-domain fusion | Cross-domain fusion (residual/normalized/quantized) | add_rms_norm_dynamic_quant |
| P14 | Sorting + TopK selection | Control flow intensive sorting kernel | top_k, arg_max |
| P15 | Step data transfer | DMA step-based read/write | transpose, strided_slice |
| P16 | Iterative loops within operators | Cache residency + convergence stability | mhc_sinkhorn |
| P17 | Convolution (im2col + Cube kernel) | Data rearrangement + single large matrix Cube | conv_2d, depthwise_conv_2d |
| P18 | Gradient convolution | Backpropagation data flow + Cube kernel | conv_3d_backprop_filter |
| P19 | Adaptive pooling | Uneven grouping reduction | adaptive_avg_pool_3d |
| P20 | Morphological dilation | Local maxima + non-standard neighborhoods | dilation_2d |
| P21 | Detection Condition Branching | IoU Comparison + Filtering Loop | nms |
| P22 | ROI Feature Extraction | Non-uniform Size Interpolation + Region Indexing | roi_align |
| P23 | Deduplication | Indirect Memory Access via Hash/Table | unique |
| P24 | Cumulative Reduction (Prefix Scanning) | Scanning-based Prefix Reduction | cummin |
| P25 | Segmented Reduction | segment_id-driven Group Reduction | unsorted_segment_sum |
| P26 | Integer Operations | Integer Core | gcd |
| P27 | Element-wise Mathematics (Dual Input) | Vector Core Dual Stream | maximum |
| P28 | INT8 Cube Core + Output Dequantization | INT8 Cube Core + Type Conversion Output | quant_matmul, weight_quant_batch_matmul |
| P29 | Engram Gating Fusion | Dual RMSNorm + Gating + Conv + Residual | engram_gate_fusion |
| P30 | MoE Gating Selection Fusion | Softmax + TopK Fusion | moe_gating_top_k_softmax |
| P31 | MoE Routing Reordering | Token Redistribution + AlltoAll | moe_re_routing, moe_finalize_routing |
| P32 | Standard Attention | Cube Core QKV + FlashAttention Tiling | mha |
| P33 | Grouped KV Attention | KV Head Sharing + Cube Core Scheduling | gqa |
| P34 | Sparse Attention | Sparse KV Selection + Tiling | sparse_flash_attention |
| P35 | KV Low-Rank Compression Attention (Attention Calculation) | Low-Rank Decompression + Scaling Dot Product Attention | mla |
| P35a | KV Low-Rank Compression Attention (Pre-processing Arrangement) | RMSNorm + Projection + RoPE Nine-Channel Arrangement | mla_prolog |
| P36 | RNN Circular Sequence | Sequence-Dependent Data Flow Arrangement | gru, lstm |
| P37 | MoE Full Fusion | GMM + Activation + Quantization Four-Step Integration | grouped_matmul_swiglu_quant |
| P38 | Interpolation/Sampling | Coordinate Mapping + Weight Interpolation | resize_bilinear, grid_sampler_3d |

> 53 Operators Map to 38 Sub-Paradigms. P32 / P33 / P34 Can Be Decomposed into Combinations of Existing Paradigms (See § 4.2, Analysis Round 6). Ultimately, 16 Selected Paradigms Are All Indivisible Basic Paradigms.

---

## 4 Selection Process

### 4.1 Four Candidate Strategies

This document Analyzes Four Selection Strategies, and Ultimately Adoptes**Hybrid Strategy**.

#### Strategy A: Full Coverage of Calculation Types

> Each Calculation Type Is Represented by 1 Operators, Ensuring All NPU Hardware Units Are Under Pressure.

- Advantage: Highest Hardware Coverage
- Disadvantage: Does Not Consider Hot Paths, Some Operators Have Low Practical Value

#### Strategy B: Priority to Large Model Hot Paths

> Selects Operators That Are Most Frequently Executed in LLM / MoE Inference, with Benchmark Results Directly Reflecting Real Model Performance.

- Advantage: Strongly Related to Model Performance
- Disadvantages: CV, detection, sequence, and other non-LLM types are missing, and the hardware coverage is incomplete.

#### Strategy C: Fusion Difficulty Gradient

> Selects In Order of L1 → L4, Creating a "Single-Core → Dual-Core → Multi-Core → Entire Image" Difficulty Gradient.

- Advantage: Clear Gradient in Evaluating Compiler/Operator Library Fusion Capabilities
- Disadvantage: Simple L1 Operators Account For A High Proportion, Unresponsive to Inference Bottlenecks

#### Strategy D: Diversity of Memory Access Modes

> Select operators that cover different memory access modes to conduct comprehensive stress testing on the DMA /Cache data path.

- Advantage: The most comprehensive evaluation of the memory subsystem.
- Disadvantage: Does not consider the distribution of computing types.

#### Final strategy: A (type coverage) as the main approach + B (hot path) as a supplementary approach.

- Hard constraint: Full coverage of paradigms (P0)
- Hard constraint: Zero overlap of paradigms (including decomposition checks) (P0)
- Constraint: Balanced proportion of categories (≤ 2 × original proportion) (P1)
- Within each paradigm, prioritize selecting hot path operators (P1)
- Ensure that each NPU hardware path has at least 1 operators under stress (P1)
- Eliminate paradigm overlap through cross-verification to form a narrative chain (P2)

### 4.2 is screened and adjusted in rounds (10 rounds)

#### 1st round of 1: Initial selection (15)

Based on strategy A+B, select 1 representatives for each core paradigm:

| # | Operators | Level | Paradigm |
|---|------|-------|------|
| 1 | gelu | L1 | Element-wise activation |
| 2 | swi_glu | L1 | Gating activation |
| 3 | rms_norm | L2 | Simple Reduction → Normalization |
| 4 | softmax | L2 | Complex Reduction → Normalization |
| 5 | apply_adam_w | L2 | Optimizer with multiple input composites |
| 6 | apply_rotary_pos_emb | L2 | Rotational Position Encoding |
| 7 | gather | L2 | Random index reading |
| 8 | conv_2d | L3 | convolution |
| 9 | grouped_matmul | L3 | Batch Cube core scheduling |
| 10 | dequant_swiglu_quant | L3 | Inverse quantization → activation → quantization fusion |
| 11 | top_k | L3 | Sorting + TopK selection |
| 12 | nms | L3 | Detection Condition Branching |
| 13 | transpose | L3 | Step data transfer |
| 14 | mhc_sinkhorn | L3 | Iterative loops within operators |
| 15 | mha | L4 | Standard Attention |

#### 1st round of 2: Correction of Level distribution

The initial plan for L1 was severely insufficient (1 / 15 = 7%, original 15%), with L3 being overweighted. Adjust according to the original proportion:

- Add L1 **foreach_addcdiv_scalar**(TensorList batch scheduling paradigm, unique for the entire set)
- Add L4 **gqa** + **lstm** → Form mha→gqa→sfa attention gradients
- Remove nms (conditional branches can be replaced by mhc_sinkhorn iteration loops)

#### 1st round of 3: Elimination of paradigm overlap (Category 1: Overlap of similar paradigms)

Review found two instances of overlap within the same paradigm:

| Overlapping groups | Problem. | Decision-making |
|--------|------|------|
| gelu ↔ swi_glu | Both belong to the element-wise activation paradigm. swi_glu (gating activation) covers a more comprehensive range. | **Remove gelu.**swi_glu exclusively covers this paradigm. |
| conv_2d ↔ grouped_matmul | Both belong to the Cube kernel matrix multiplication paradigm. conv_2d is not included in the LLM hot path, and the data rearrangement in im2col can be indirectly covered by transpose. | **Remove conv_2d.** |

After removing gelu and conv_2d, add two highly valuable missing operators:

| Add operators. | Add paradigms. | Reason. |
|----------|----------|------|
| **dynamic_quant** (L2) | Per-token dynamic quantization (P8). | A unique quantization entry paradigm for the entire set; forms a quantization closed loop with dequant_swiglu_quant. |
| **add_rms_norm_dynamic_quant** (L3) | Add, Norm, and Quant three-domain fusion (P13). | DeepSeek decode path; forms a "single-step vs. fusion" comparison with rms_norm. |

#### The 4 round: Elimination of redundancy (apply_ * multi-input composite overlap).

Review reveals that apply_adam_w (optimizer) and apply_rotary_pos_emb (position encoding) both belong to the "apply_ * multi-input composite operation" paradigm. They share the same hardware characteristics (high IO throughput + multi-tensor dependency), and apply_adam_w is a training optimizer, not included in the inference hot path.

- **Remove apply_adam_w.**
- foreach_addcdiv_scalar independently represents the TensorList batch scheduling paradigm. It no longer relies on the reason of "comparison with apply_adam_w".

#### The 5 round: Expanded to 16, added the scatter-write paradigm.

Currently, 15 operators cover 15 paradigms, but**The scatter-write paradigm is missing. The write mode spectrum is incomplete:**Missing. The write-mode spectrum is incomplete:

```text
*sequential → strided → sorted partial → random index-driven ← Missing*
*(softmax output) (transpose) (top_k) (?)*
```

Extended to 16, added in **scatter**(L2), reason:

- Random writing is more difficult to optimize than random reading (conflict writing, atomicity, write merging), making it easier to expose bottlenecks at the NPU write side
- Scatter has unique correctness challenges (duplicate index handling, dependency on writing order)
- After completing the write mode spectrum, 4 write modes are fully covered

#### Round 6: Combined decomposition check - mha, gqa, sfa replaced

Stricter definition of "paradigm zero overlap":**Not only requires different paradigm names, but also ensures that the core computation of operators cannot be decomposed into combinations of existing operator paradigms**.

Review found that all three attention operators can be decomposed:

| Operators | Decomposition | Already covered |
|------|------|----------|
| **mha** | QKV projection (matmul) + Softmax + output projection (matmul) | grouped_matmul(P11) + softmax(P5) + grouped_matmul(P11) |
| **gqa** | Similar to mha, only the number of KV heads is reduced | Same (parameter configuration differences, not paradigm differences) |
| **sfa** | sparseIndices selection + QKV (matmul) + Softmax + output (matmul) | scatter(P10) + grouped_matmul(P11) + softmax(P5) |

Decision:

- **Remove mha**, replace with **mla_prolog** (L4)
  - mla_prolog is a unique "9 -input multi-step preprocessing arrangement" paradigm (RMSNorm → Q projection → K projection → RoPE → 9 path data flow)
  - Involves reduction engine (Cube core projection) + vector core (RoPE trigonometric functions) + reduction engine (RMSNorm) three-domain concurrency
  - Non-decomposable: 9 -input arrangement mode is a unique system-level challenge

- **Remove gqa**
  - The unique feature of gqa, "KV head sharing", is a scheduling optimization variant of mha, not an independent paradigm
  - After removing mha, gqa becomes an isolated item without a baseline comparison

- **Remove sfa**, replace with **mla** (L4)
  - The KV low-rank decompression + attention calculation paradigm of mla includes a combination of Cube cores + softmax, but "on-the-fly KV decompression" is unique to the entire set: the attention core internally includes a low-rank projection step.
  - mla_prolog + mla formation**Complete MLA flow pipeline**Preprocessing → Attention calculation, the narrative ability is much stronger than SFA's solo efforts in evaluation

#### Round 7: Incorporate INT8 Cube kernel paradigm

After removing mha, gqa, SFA, review reveals**INT8 Cube kernel hardware path**No operator covers it. All Cube kernel paths of existing 15 operators are float16 / bfloat16, with a blank evaluation for INT8 quantization inference scenarios.

Incorporate **quant_matmul** (L3), reason:

- The only operator using INT8 Cube kernel in the entire set—input int8 quantization matrix, Cube kernel performs integer matrix multiplication, output is inversely quantized to float16 / bf16
- INT8 Cube kernel is an independent physical computing path on NPU (8bit accumulator, independent scheduler, 2 × throughput density), completely different from the float Cube kernel

#### Round 8: Final verification (v2. 0 finalized)

16 operators pass three checks one by one:

1. **Paradigm uniqueness**: Each operator represents a non-decomposable basic paradigm.
2. **Hardware path coverage**: Vector cores, float Cube cores, INT8 Cube cores, reduction engines, and DMA all have pressure application capabilities.
3. **Level distribution**: All Level deviations ≤ ± 3%

#### Round 9: Optimization of quantization proportion (v3. 0)

Review reveals too high proportion of quantization-related operators:

| | Pure quantization operators | Content-based components | Total |
|--|-----------|-----------|------|
| v2, 0 selected | 3 (DynamicQuant, QuantMatmul, DequantSwigluQuant) | 1 (AddRmsNormDynamicQuant) | **4/16 = 25%** |
| Original proportion | 5/53 = 9.4% | — | 9.4% |
| Bias | 3.2× | — | **2.7 × — Exceeds the upper limit of 2 ×** |

Analyze the replaceability of each quantization operator:

| Quantization operator | Unique hardware path | Consequences of removal | Replaceability |
|----------|------------|----------|----------|
| DynamicQuant | Reduction engine (per-token max) + type conversion | The quantization narrative loses its "entry point", but QuantMatmul itself contains the entry quantization logic | ⚠️ **Highest** |
| QuantMatmul | INT8 Cube core (unique to the entire set) | INT8 reasoning hardware path is blank | ❌ Not replaceable |
| DequantSwigluQuant | Float Cube core + vector core integration | The quantization narrative loses its "exit point" | ❌ Not replaceable |

Removal **DynamicQuant**, reason:

1. Per-token max reduction has structural overlap with rms_norm's reduction paradigm (both involve "extracting statistics along dimensions → scaling element by element")
2. QuantMatmul itself already contains quantization entry logic (INT8 input → Cube core → inverse quantization output)
3. After removal, the quantization narrative becomes two steps, but the core comparison dimension (INT8 vs float Cube core) is retained

Incorporate **cummin** (L2), reason:

- Prefix scan reduction (P24) is unique to the entire set**Order-dependent pattern**: output[i] = min(input[0..i])
- Composed of rms_norm (global broadcast dependency) and top_k (no order dependency)**Reduction dependency spectrum**
- mhc_sinkhorn's iterative dependency is bidirectional convergence, which is fundamentally different from cummin's one-way increasing dependency and cannot be indirectly covered

Correction of quantization proportion after removal:

| | Pure quantization operators | Content-based components | Total |
|--|-----------|-----------|------|
| v3, 0 selected | 2 (QuantMatmul, DequantSwigluQuant) | 1 (AddRmsNormDynamicQuant) | **3/16 = 18.75%** |
| Original proportion | 5/53 = 9.4% | — | 9.4% |
| Bias | — | — | **2.0 × — Complies with ≤ 2 × Upper Limit** ✅ |

#### Round 10: Memory read-write closed loop (v3, 0)

Currently, in 16 operators, scatter(P10) exclusively uses the random memory access paradigm, but lacks a read-end reference. Add it in **gather** It can form a scatter-read + scatter-write closed loop, directly answering the key question of "Are the read and write ends of NPU and DMA symmetric?"

1 slots need to be freed up. Review the replaceability of each operator:

| Operators | Non-replaceable | Reason. |
|------|-----------|------|
| swi_glu, foreach_addcdiv_scalar, rms_norm, softmax, apply_rotary_pos_emb, cummin, scatter, grouped_matmul, quant_matmul, dequant_swiglu_quant, add_rms_norm_dynamic_quant, top_k, transpose, mla_prolog, mla | 🔒 Non-replaceable | Each represents a unique paradigm; remove those that lead to empty paradigms |
| **mhc_sinkhorn** | ⚠️ **Lowest** | The iterative loop within the operator(P16) is unique, but**It is not part of any mainstream hot paths**(Only for DeepSeek mHC modules); reducing to two points(broadcast + prefix-scan) still has comparative value |

Removal **mhc_sinkhorn**Add it in **gather**, reason:

1. mhc_sinkhorn is not part of mainstream hot paths, so its practical value is limited
2. Gather + scatter**Memory read-write closed loop**The narrative value of mhc_sinkhorn's isolated iteration is higher than that of other options:
   - Scatter-read vs scatter-write directly reveals the symmetry of DMA's read-write end
   - Scatter alone cannot answer "How much is the performance difference between random read and random write?"
3. Reducing to two points(broadcast → prefix-scan) is still valid. The third point(iterative) can be added by extended candidates

---

## Final selection for 5

### List of 5.1 operators

| # | Operators | Level | Core paradigms | Value of mainstream paths |
|---|------|-------|----------|-------------|
| 1 | **SwiGLU** | L1 | Gating activation(P2) | LLaMA/DeepSeek FFN |
| 2 | **ForeachAddcdivScalar** | L1 | TensorList batch scheduling(P3) | Optimizer primitives / batch kernel emissions |
| 3 | **RmsNorm** | L2 | Simple reduction → normalization(P4) | LLM pre-norm |
| 4 | **Softmax** | L2 | Complex Reduction → Normalization (P5) | All Transformer Attention |
| 5 | **ApplyRotaryPosEmb** | L2 | Rotational Position Encoding (P6) | RoPE Inference Path |
| 6 | **Cummin** | L2 | Prefix Scan Reduction (P24) | Unique Paradigm of Sequential Dependency Chain |
| 7 | **Scatter** | L2 | Random Index Writing (P10) | Random Memory Access at the Writing End |
| 8 | **Gather** | L2 | Random Index Reading (P9) | Random Memory Access at the Reading End |
| 9 | **GroupedMatmul** | L3 | Batch Float Cube Kernel Scheduling (P11) | MoE dispatch |
| 10 | **QuantMatmul** | L3 | INT8 Cube Kernel + Output Dequantization (P28) | INT8 Quantization Inference Core |
| 11 | **DequantSwigluQuant** | L3 | Dequantization → Activation → Quantization Fusion (P12) | MoE Quantization Inference Output |
| 12 | **AddRmsNormDynamicQuant** | L3 | Add, Norm, and Quant three-domain fusion (P13). | DeepSeek-V3 decode |
| 13 | **TopK** | L3 | Sorting + TopK Selection (P14) | MoE gating + sampling |
| 14 | **Transpose** | L3 | Step Data Transfer (P15) | Baseline for Memory Access Reordering |
| 15 | **MlaProlog** | L4 | 9 -Input Multi-Step Preprocessing Arrangement (P35a) | DeepSeek - V3 Preprocessing Before Decoding |
| 16 | **MLA** | L4 | KV Low-Rank Decompression + Attention Calculation (P35) | DeepSeek - V2 / V3 Core Attention |

### 5.2 Level Distribution

| Level | Quotas | Proportion | Original proportion | Bias |
|-------|------|------|----------|------|
| L1 | 2 | 12.5% | 15.1% | −2.6% ✅ |
| L2 | 6 | 37.5% | 30.2% | +7.3% ✅ |
| L3 | 5 | 31.3% | 39.6% | −8.3% ✅ |
| L4 | 2 | 12.5% | 15.1% | −2.6% ✅ |

> All Deviations ≤ ± 10%, distribution is reasonable. L2 is slightly heavier (+7.3%) because the original L2 and 16 operators have high density of effective paradigms (normalization, encoding, indexing, scanning), and the quotas for 6 are reasonable.

### Verification of Paradigm Coverage by 5.3

| # | Paradigm | Representative operators | Hardware Path | Indivisible |
|---|------|----------|----------|----------|
| 1 | Gating activation(P2) | swi_glu | Vector kernel | ✅ Includes splitting + gating multiplication |
| 2 | TensorList batch scheduling(P3) | foreach_addcdiv_scalar | Batch Kernel Emission Engine | ✅ Multi-tensor concurrent emission |
| 3 | Simple reduction → normalization(P4) | rms_norm | Reduction engine + Vector kernel | ✅ Unique reduction path for mean(x²) |
| 4 | Complex Reduction → Normalization (P5) | softmax | Reduction engine + Vector kernel | ✅ Unique dual reduction path for max+exp-sum |
| 5 | Rotational Position Encoding (P6) | apply_rotary_pos_emb | Vector kernel (trigonometric functions) | ✅ Unique complex rotation pattern |
| 6 | Prefix Scan Reduction (P24) | cummin | Vector kernel sequential scanning | ✅ Unique element-by-element dependency chain |
| 7 | Random Index Writing (P10) | scatter | DMA scatter-write | ✅ Conflict writing + atomicity uniqueness |
| 8 | Random Index Reading (P9) | gather | DMA scatter-read | ✅ Unique discontinuous collection reading |
| 9 | Batch Float Cube Kernel Scheduling (P11) | grouped_matmul | float16 / bf16 Cube kernel | ✅ Unique multi-small matrix parallel scheduling |
| 10 | INT8 Cube kernel + output dequantization (P28) | quant_matmul | **INT8 Cube kernel** | ✅ 8bit accumulator + independent scheduler |
| 11 | Dequantization → Activation → Quantization Fusion (P12) | dequant_swiglu_quant | Float Cube kernel + Vector kernel | ✅ Three-step fusion for intermediate variable elimination |
| 12 | Add, Norm, and Quant three-domain fusion (P13). | add_rms_norm_dynamic_quant | Reduction + Vector + Type conversion | ✅ Cross-residual / normalization / quantization domains |
| 13 | Sorting + TopK Selection (P14) | top_k | Control flow intensive sorting kernel | ✅ Sorting kernel + unique selection output |
| 14 | Step Data Transfer (P15) | transpose | DMA step-based read/write | ✅ Unique dimension rearrangement pattern |
| 15 | 9 -Input Multi-Step Preprocessing Arrangement (P35a) | mla_prolog | Cube + Vector + Reduction + DMA four-domain concurrency | ✅ Unique nine-route data flow orchestration |
| 16 | KV Low-Rank Decompression + Attention Calculation (P35) | mla | Cube kernel + Vector kernel | ✅ On-the-fly KV decompression nested attention |

**16 operators = 16 decomposable basic paradigms, with a strict one-to-one correspondence, zero overlap and zero omission.**

### 5.4 hardware path coverage verification

| Hardware Path | Stressful operators | Overlapping |
|----------|----------|------|
| Vector cores (element-wise) | swi_glu | ✅ |
| Vector kernel (trigonometric functions) | apply_rotary_pos_emb | ✅ |
| Vector cores (sequential scanning) | cummin | ✅ |
| float16 / bf16 Cube kernel | grouped_matmul | ✅ |
| **INT8 Cube kernel** | **quant_matmul** | ✅ |
| Reduction engines (global) | rms_norm, softmax | ✅ |
| DMA sequential read/write | transpose | ✅ |
| DMA random read | gather | ✅ |
| DMA random write | scatter | ✅ |
| Batch Kernel Emission Engine | foreach_addcdiv_scalar | ✅ |
| Control flow-intensive cores | top_k | ✅ |
| Multi-domain concurrent scheduling | mla_prolog, mla | ✅ |

### 5.5 category proportion verification

| Functional categories | Number of selections | Selection proportion | Original proportion | Deviation multiple | Compliance status |
|----------|--------|----------|----------|----------|----------|
| Quantization-related | 2 pure quantization + 1 quantization components = 3 | 18.75% | 9.4% | 2.0× | ✅ ≤2× |
| Normalization-related | 2 (rms_norm, softmax) | 12.5% | 5.7% | 2.2× | ✅ ≤2× |
| Attention-related | 2 (mla_prolog, mla) | 12.5% | 15.1% | 0.8× | ✅ ≤2× |
| Index-related | 2 (scatter, gather) | 12.5% | 5.7% | 2.2× | ✅ ≤2× |
| Others | 7 | 43.75% | — | — | ✅ |

---

## 6 evaluation narrative chain

There are five comparable evaluation narrative chains among the selected operators, which can answer key performance questions:

### 6.1 quantization path comparison

```text
*QuantMatmul (L3, INT8 Cube core) ↔ GroupedMatmul (L3, float Cube core)*
QuantMatmul(L3) → DequantSwigluQuant(L3)
```

| Comparison dimensions | QuantMatmul | GroupedMatmul | DequantSwigluQuant |
|----------|-------------|---------------|-------------------|
| Cube core types | INT8 | float16/bf16 | float16/bf16 |
| Data Flow Direction | int8 → int8 → float | float → float | int8 → float → int8 |
| Evaluation Issues | INT8 vs. float Core in Terms of Actual Throughput? | baseline | How Much Accuracy Recovery After Inverse Quantization + Activation? |

### Comparison of Fusion Benefits for 6.2

```text
*RmsNorm (L2, Single-Step Normalization) ↔ AddRmsNormDynamicQuant (L3, Three-Domain Fusion)*
```

| Comparison dimensions | RmsNorm | AddRmsNormDynamicQuant |
|----------|---------|----------------------|
| Operation Range | Single Normalization | Residual Addition + Normalization + Quantization |
| Number of Kernel Calls | 1 | 1 (After Fusion) vs. 3 (Without Fusion) |
| Evaluation Issues | Performance of Normalization Itself | How Much Faster is Fusion Compared to the Three-Step Approach? What Benefits Are There in Eliminating Intermediate Variables? |

### Flow Pipeline for 6.3 and MLA

```text
*MlaProlog (L4, Preprocessing) ↔ MLA (L4, Attention Calculation)*
```

| Comparison dimensions | MlaProlog | MLA |
|----------|-----------|-----|
| Calculation Phase | RMSNorm + Q/K Projection + RoPE | KV: Decompression + Scaling Dot Product Attention + Output Projection |
| Input Numbers | 9 | 5 |
| Evaluation Issues | What Percentage of MLA's entire process is Consumed by Preprocessing? | What Benefits Are There in Combining Preprocessing and Attention into a Single Kernel? |

> mla_prolog Contains RMSNorm and RoPE internally, forming a second comparison with independently selected rms_norm (P4) and apply_rotary_pos_emb (P6):**Two-Step Approach vs. Nine-Lane Fusion**.

### Writing Mode Spectrum for 6.4

```text
Sequential → Strided → Sorted Partial → Random Index-driven
*(Softmax Output) (Transpose) (top_k) (Scatter)*
```

| Writing Mode | Representative operators | Behavior of DMA |
|----------|----------|----------|
| Continuous Sequential Writing | Softmax output | Full bandwidth sequential writing, optimal case |
| Step-by-step writing | transpose | Discontinuous writing with fixed step size |
| Partial sorting writing | top_k | Writing only the first K positions, reducing the writing range |
| Random index writing | scatter | Index-driven completely random writing, worst case |

### 6.5 memory access read-write loop

```text
*Gather(L2, random read) ↔ Scatter(L2, random write)*
DMA scatter-read ↔ DMA scatter-write
```

| Comparison dimensions | Gather | Scatter |
|----------|--------|---------|
| Memory access direction | Read end: collecting data from scatter positions | Write end: distributing data to scatter positions |
| Hardware complexity | DMA has room for read-coalesce optimization | Writing merging is more difficult, involving conflict handling + atomicity |
| Correctness challenges | Low (read does not modify write target) | High (duplicate indexes + writing order) |
| Evaluation Issues | How much does the random read bandwidth of NPU decrease? | How much slower is random write compared to random read? Is the read-write symmetry of DMA balanced? |

> This loop can reveal **The symmetry (or asymmetry) of the read-write ends of NPU and DMA**—— If scatter is significantly slower than gather, it indicates insufficient optimization at the write end; if the two are close, it indicates balanced read-write paths for DMA. This is a question that cannot be answered solely based on scatter.

### 6.6 reduction depends on spectrum

```text
*Broadcast dependency → Prefix-scan dependency*
(rms_norm)       (cummin)
```

| Dependency pattern | Operators | Pressure points of NPU |
|----------|------|-----------|
| broadcast | rms_norm | Reduction → Single-value broadcast → Element-by-element, easiest for parallel processing |
| prefix-scan | cummin | The dependency chain increases element by element, requiring the core to execute in a specific order. |

> Two-point spectroscopy reveals the difference in processing capabilities between "fully parallel" and "fully sequential" dependencies. If we expand to 17, adding mhc_sinkhorn (iterative dependencies) can form a complete three-point spectrum.

---

## Explanation for the absence of 7 in the operators list.

The following 37 operators are not included. According to the strict criteria of v3 and 0, they can be divided into three categories:

### The 7.1 paradigm has been covered by selected operators (same name paradigms).

| Operators not included in the list. | Paradigms to which they belong. | Already covered |
|------------|----------|----------|
| exp | Element-wise activation (P1) | swi_glu covers gating activation (P2), while P1 is included by P2. |
| mish | Element-wise activation (P1) | Same as above |
| sigmoid | Element-wise activation (P1) | Same as above |
| gelu | Element-wise activation (P1) | Same as above (removed from Round 3) |
| masked_scale | Gating activation(P2) | swi_glu has been covered. |
| foreach_norm | TensorList batch processing (P3) | foreach_addcdiv_scalar has been covered. |
| group_norm | Simple reduction → normalization(P4) | rms_norm has been covered. |
| apply_adam_w | Multi-input combination (P7) | Overlaps with apply_rotary_pos_emb (removed from Round 4) |
| arg_max | Sorting + selection (P14) | top_k has been covered. |
| adaptive_avg_pool_3d | Adaptive pooling (P19) | rms_norm covers reduction paradigms |
| dilation_2d | Morphological dilation (P20) | top_k covers local maximum selection |
| roi_align | ROI features (P22) | Scatter covers area index writing |
| unique | Deduplication (P23) | Scatter indirectly covers indirect memory access |
| unsorted_segment_sum | Segmented reduction (P25) | rms_norm covers grouping reduction |
| maximum | Element-wise mathematics (P27) | swi_glu covers element-wise dual input |
| conv_2d | Convolution (P17) | grouped_matmul (P11) + transpose(P15) combination coverage (removed in the 3 round) |
| depthwise_conv_2d | Convolution (P17) | Same as above |
| conv_3d_backprop_filter | Gradient convolution(P18) | grouped_matmul covers Cube kernel |
| weight_quant_batch_matmul | INT8 Cube kernel(P28) | quant_matmul has been covered. |
| engram_gate_fusion | Gating fusion(P29) | add_rms_norm_dynamic_quant (P13) covers multi-domain fusion |
| moe_gating_top_k_softmax | MoE gating(P30) | softmax(P5) + top_k (P14) cover separately |
| moe_re_routing | MoE routing(P31) | Scatter(P10) covers random writing |
| moe_finalize_routing | MoE routing(P31) | Same as above |

### 7.2 can be decomposed into selected paradigm combinations(v2. 0 adds new categories)

| Operators not included in the list. | Decomposition | Decision rounds |
|------------|------|----------|
| **mha** | grouped_matmul(P11) + softmax(P5) + grouped_matmul(P11) | Removed in the 6 round, replaced with mla_prolog (P35a) |
| **gqa** | Same as mha, number of heads in KV is only a parameter difference | Removed in the 6 round |
| **sparse_flash_attention** | scatter(P10) + grouped_matmul(P11) + softmax(P5) | Removed in the 6 round, replaced with mla(P35) |
| cross_entropy_loss | softmax(P5) + vector kernel(log+ NLLLoss) | softmax covers the core reduction part |
| strided_slice | Multi-variatization of transpose(P15) | Transpose covers the step-by-step memory access baseline |
| grouped_matmul_swiglu_quant | grouped_matmul (P11) + dequant_swiglu_quant (P12) combination | No new paradigms |

### 7.3 category proportion constraints removed(v3. 0 adds new categories)

| Operators not included in the list. | Paradigm | Reason for removal |
|------------|------|----------|
| **dynamic_quant** | Per-token dynamic quantization (P8). | The quantization ratio exceeds the upper limit of 2 (25% vs original 9.4%); the per-token max reduction has structural overlap with rms_norm; QuantMatmul itself includes entry quantization logic (removed in round 9) |
| **mhc_sinkhorn** | Iterative loops within operators (P16) | Creating space for Gather; not in the mainstream hot path; the hardware pressure from iterative dependencies and cummin prefix scanning dependencies exceeds the complementary value of gather↔scatter read/write (removed in round 10) |

### 7.4 lacks priority in the paradigm (non-hot path + no unique hardware path)

| Operators not included in the list. | Paradigm | Reasons for not being selected |
|------------|------|------------|
| lstm | RNN loop sequence (P36) | LLM era; RNN marginalized |
| gru | RNN loop sequence (P36) | Same as above |
| nms | Detection condition branches (P21) | Detection path for CV, not a hot path for LLM |
| gcd | Integer operations (P26) | No unique hardware path |
| resize_bilinear | Interpolation (P38) | Non-hot path |
| grid_sampler_3d | Interpolation (P38) | Same as above |

---

## Suggestions for using 8

### Quick evaluation of 8.1

This design corresponds to 53 of Season1, not the current Season2. Use the archive path when reproducing the following 16 problems; CLI does not have it `--task-list` Parameters. The command is executed in the root directory of the repository; candidate wheels and operating environment need to be prepared in advance; reports are generated for each problem

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
for op in \
  swi_glu foreach_addcdiv_scalar rms_norm softmax apply_rotary_pos_emb \
  cummin scatter gather grouped_matmul quant_matmul dequant_swiglu_quant \
  add_rms_norm_dynamic_quant top_k transpose mla_prolog mla; do
  python -m kernel_eval.cli eval --bench-name cann \
    --task-dir archives/season1/tasks/level*/"$op" || exit $?
done
```

### Special analysis of the narrative chain of 8.2

| Analysis target | Comparative operators | Key metrics |
|----------|----------|----------|
| INT8 vs float Cube kernel throughput | quant_matmul ↔ grouped_matmul | HW time/data volume, compared after normalization |
| Quantization output accuracy recovery | quant_matmul → dequant_swiglu_quant | Relative error, absolute error |
| Quantification of fusion benefits | rms_norm ↔ add_rms_norm_dynamic_quant | Time ratio, kernel call frequency ratio of HW |
| Flow pipeline bottleneck of MLA | mla_prolog ↔ mla | Time proportion of each stage HW |
| Preprocessing and fusion of MLA | rms_norm + apply_rotary_pos_emb ↔ mla_prolog | Time ratio between two-step division and nine-way fusion of HW |
| Symmetry of read-write ends of DMA | gather ↔ scatter | Comparison of time/data volume for HW, read-end vs write-end |
| Performance degradation at the write-end | Softmax output → transpose → top_k → scatter | HW time/data volume, compared after normalization |
| Comparison of reduction dependencies | rms_norm ↔ cummin | Comparison of parallelism vs sequential processing for HW in terms of time/data volume |

### Regular expansion verification of 8.3

It is recommended to perform a complete 53 operator evaluation once a quarter to verify whether the Micro-Benchmark subset still effectively represents the overall evaluation results. If the correlation coefficient between Micro-Benchmark scores and complete evaluation scores is less than 0.9, the selection strategy needs to be re-examined.

### List of candidates for 8.4 expansion

If the Micro-Benchmark needs to be expanded in the future (e.g., from 17 to 18), the candidates should be added in order of priority:

| Priority | Candidates for operators | Paradigm | Reason. |
|--------|----------|------|------|
| 1 | **mhc_sinkhorn** (L3) | Iterative loops within operators (P16) | The third point of the reduction dependency spectrum (iterative), completing the three-point spectrum of broadcast→prefix-scan→iterative |
| 2 | **dynamic_quant** (L2) | Per-token dynamic quantization (P8). | Restoration of the complete three-step pipeline (entry→core→exit) for quantized narratives |
| 3 | **conv_2d** (L3) | im2col + single large Cube kernel (P17) | Scheduling of single large matrix Cube kernels complements the scheduling of multiple small matrix grouped_matmul |
| 4 | **depthwise_conv_2d** (L3) | Vector kernels per channel | Convolution hardware pathways different from Cube kernels |

---

## Appendix A: Complete list of 53 operators and paradigm mapping

| # | Operators | Level | Core paradigm numbers | Whether selected | Selected number/reason not selected |
|---|------|-------|-------------|----------|---------------------|
| 1 | Exp | L1 | P1 | ❌ | P1 covered by swi_glu (P2) |
| 2 | ForeachAddcdivScalar | L1 | P3 | ✅ | #2 |
| 3 | ForeachNorm | L1 | P3 | ❌ | P3 covered by foreach_addcdiv_scalar |
| 4 | Gelu | L1 | P1 | ❌ | P1 is covered by swi_glu (P2), removed in the 3 round |
| 5 | MaskedScale | L1 | P2 | ❌ | P2 covered by swi_glu |
| 6 | Mish | L1 | P1 | ❌ | P1 is covered by swi_glu(P2) |
| 7 | Sigmoid | L1 | P1 | ❌ | P1 covered by swi_glu (P2) |
| 8 | SwiGLU | L1 | P2 | ✅ | #1 |
| 9 | ApplyAdamW | L2 | P7 | ❌ | Overlaps with apply_rotary_pos_emb, removed in the 4 round |
| 10 | ApplyRotaryPosEmb | L2 | P6 | ✅ | #5 |
| 11 | ArgMax | L2 | P14 | ❌ | P14 covered by top_k |
| 12 | CrossEntropyLoss | L2 | P5+P4 | ❌ | Can be decomposed into softmax(P5) + element-wise processing |
| 13 | Cummin | L2 | P24 | ✅ | # 6 (added in the 9 round) |
| 14 | DynamicQuant | L2 | P8 | ❌ | Quantization ratio exceeds 2 × upper limit, removed in the 9 round; extension candidate # 2 |
| 15 | Gather | L2 | P9 | ✅ | # 8 (added in the 10 round) |
| 16 | Gcd | L2 | P26 | ❌ | Insufficient priority |
| 17 | GridSampler3D | L2 | P38 | ❌ | Insufficient priority |
| 18 | GroupNorm | L2 | P4 | ❌ | P4 covered by rms_norm |
| 19 | Maximum | L2 | P27 | ❌ | P27 covered by swi_glu |
| 20 | ResizeBilinear | L2 | P38 | ❌ | Insufficient priority |
| 21 | RmsNorm | L2 | P4 | ✅ | #3 |
| 22 | Scatter | L2 | P10 | ✅ | #7 |
| 23 | Softmax | L2 | P5 | ✅ | #4 |
| 24 | UnsortedSegmentSum | L2 | P25 | ❌ | P25 covered by rms_norm |
| 25 | AdaptiveAvgPool3D | L3 | P19 | ❌ | P19 is covered by the reduction paradigm of rms_norm |
| 26 | AddRmsNormDynamicQuant | L3 | P13 | ✅ | #12 |
| 27 | Conv2D | L3 | P17 | ❌ | Can be decomposed into grouped_matmul(P11) + transpose(P15); removed in the 3 round |
| 28 | Conv3DBackpropFilter | L3 | P18 | ❌ | P18 covered by grouped_matmul (P11) |
| 29 | DepthwiseConv2D | L3 | P17 | ❌ | Same as Conv2D; extension candidate # 4 |
| 30 | DequantSwigluQuant | L3 | P12 | ✅ | #11 |
| 31 | Dilation2D | L3 | P20 | ❌ | P20 covered by top_k (P14) |
| 32 | EngramGateFusion | L3 | P29 | ❌ | P29 covered by add_rms_norm_dynamic_quant (P13) |
| 33 | GroupedMatmul | L3 | P11 | ✅ | #9 |
| 34 | MhcSinkhorn | L3 | P16 | ❌ | To free up space for Gather, removed in the 10 round; extension candidate # 1 |
| 35 | MoeFinalizeRouting | L3 | P31 | ❌ | P31 is covered by scatter(P10) |
| 36 | MoeGatingTopKSoftmax | L3 | P30 | ❌ | Can be decomposed into softmax(P5) + top_k(P14) |
| 37 | MoeReRouting | L3 | P31 | ❌ | P31 is covered by scatter(P10) |
| 38 | NMS | L3 | P21 | ❌ | Insufficient priority |
| 39 | QuantMatmul | L3 | P28 | ✅ | #10 |
| 40 | ROIAlign | L3 | P22 | ❌ | P22 is covered by scatter(P10) |
| 41 | StridedSlice | L3 | P15 | ❌ | P15 is covered by transpose |
| 42 | TopK | L3 | P14 | ✅ | #13 |
| 43 | Transpose | L3 | P15 | ✅ | #14 |
| 44 | Unique | L3 | P23 | ❌ | P23 is indirectly covered by scatter(P10) |
| 45 | WeightQuantBatchMatmul | L3 | P28 | ❌ | P28 covered by quant_matmul |
| 46 | GQA | L4 | P33 | ❌ | Can be decomposed into grouped_matmul(P11) + softmax(P5); removed in the 6 round |
| 47 | GroupedMatmulSwigluQuant | L4 | P37 | ❌ | Can be decomposed into grouped_matmul(P11) + dequant(P12) |
| 48 | GRU | L4 | P36 | ❌ | Insufficient priority |
| 49 | LSTM | L4 | P36 | ❌ | Same as GRU |
| 50 | MHA | L4 | P32 | ❌ | Can be decomposed into grouped_matmul(P11) + softmax(P5); removed in the 6 round |
| 51 | MLA | L4 | P35 | ✅ | #16 |
| 52 | MlaProlog | L4 | P35a | ✅ | #15 |
| 53 | SparseFlashAttention | L4 | P34 | ❌ | Can be decomposed into scatter(P10) + grouped_matmul(P11) + softmax(P5); removed in the 6 round |
