# AttentionResidual Operator API

## 1. Operator Overview

Block Attention Residuals: A forward aggregation operator for block-level attention residuals. It replaces the fixed addition residual connections in Transformer with attention aggregation that changes with the input along the depth direction (block axis)**: The input of the current layer is no longer**, but a weighted sum of the outputs of previous blocks. The weights are determined by a learned pseudo-queryp vector that scores the normalized block representations and then performs a softmax along the block axis. `x + f(x)`Instead, it is the weighted sum of the outputs from the previous blocks. The weights are represented by a learnable pseudo-question vector, which is normalized and then used to score the blocks along the block axis, followed by a softmax operation.

This operator is the**core of single-step fusion**(Stateless, tensor-in/ tensor-out), corresponding to the fusion of four operators into a single kernel in the inference engine: RMSNorm (key path) → Pseudo-queryp projection scoring → Depth softmax → Weighted summation, and finally gate mixing with the input of the current layer.

**Main Use Cases**:
- Large model inference using Attention Residuals / Block AttnRes structure (residual connection substitute)
- Verification of the fusion kernel for deep feature aggregation structures

**Operator Characteristics**:
- Difficulty level: L4 (FusedComposite)
- Four tensors input (v_stack, x, w, gamma) + Two scalar attributes (alpha, epsilon), single output
- Fusion of RMSNorm, token-level depth scoring, softmax (block axis), weighted summation, and gate mixing
- Bandwidth dominance: Deep stacked tensors `v_stack` The entire read is the main data volume

**Provenance explanation (only for traceability, not as a basis for implementation)**: The mechanism comes from the Kimi team
Technical Report on "Attention Residuals" (arXiv: 2603.15031) and its reference repository
Block AttnRes pseudocode for MoonshotAI /Attention-Residuals; the formulas provided in this document are
The unique authoritative definition of this task**Only this document should be relied upon for implementation.**Implementation can be done based solely on this document.

## 2. Operator Definition

### Formula

Denote the input stacking block as $V \in \mathbb{R}^{N \times B \times T \times D}$(N blocks, batch B, sequence T, hidden dimension D), input of the current layer $x \in \mathbb{R}^{B \times T \times D}$, pseudo-question $w \in \mathbb{R}^{D}$, weights of RMSNorm $\gamma \in \mathbb{R}^{D}$, gating scalar $\alpha$ And numerical stabilization terms $\varepsilon$:

**Step 1 — Key path RMSNorm (along D, for each (n,b,t) vector)**:

$$
k_{n,b,t,d} \;=\; \frac{v_{n,b,t,d}}{\sqrt{\tfrac{1}{D}\sum_{d'=1}^{D} v_{n,b,t,d'}^{2} \;+\; \varepsilon}}\;\cdot\;\gamma_d
$$

**Step 2 — Pseudo-question scoring (for each token, for each block, scalar scores, including $\sqrt{D}$ Temperature)**:

$$
s_{n,b,t} \;=\; \frac{1}{\sqrt{D}}\sum_{d=1}^{D} w_d \, k_{n,b,t,d}
$$

**Step 3 — Deep softmax (along the block axis n)**:

$$
p_{n,b,t} \;=\; \frac{e^{\,s_{n,b,t}}}{\sum_{n'=1}^{N} e^{\,s_{n',b,t}}}
$$

**Step 4 — Weighted summation of the original (unnormalized) block representation**:

$$
\mathrm{agg}_{b,t,d} \;=\; \sum_{n=1}^{N} p_{n,b,t}\, v_{n,b,t,d}
$$

**Step 5 — Gating mixing (residual replacement semantics)**:

$$
y_{b,t,d} \;=\; (1-\alpha)\, x_{b,t,d} \;+\; \alpha\, \mathrm{agg}_{b,t,d}
$$

### Numerical accuracy conventions

- After the input tensor is read in with dtype (bfloat16 / float16),**All intermediate calculations are performed in float32**
  (Square mean, dot product, softmax, weighted summation, gating mixing), the final output is converted back to the input dtype.
- The softmax implementation should satisfy numerical stability (equivalent to subtracting the maximum value along n first; the mathematical result of this formula is the same).
- **Numerical path freedom**: Any calculation path that meets the accuracy threshold is valid (including intermediate representations with higher/lower accuracy
  , rearrangement summation, block accumulation, etc.); the accuracy threshold is the only criterion.

### Domain and special values

- The input domain of this operator is**Finite real numbers**(finite): All tensors must not contain values of NaN / ±Inf.
  Ensured by the value_range of the case; no behavior defined for non-finite inputs is required.
- $N \ge 2$ **Hard constraint**When N = 1, the softmax operation degenerates to a constant 1, and the output is independent of the scoring path.
  Not within the domain of this operator.
- $\alpha \in [0.05,\, 0.95]$ **Hard constraint**Ensure that both branches of gating (x-branch and aggregation branch) are within the domain.
  Always valid data dependencies; no inputs can be skipped.

## 3. API Specification

### Prototype

```python
attention_residual(Tensor v_stack, Tensor x, Tensor w, Tensor gamma, float alpha, float epsilon=1e-6) -> Tensor y
```

### Input Parameters

| Parameter | Type | dtype | Shape | Description |
|---|---|---|---|---|
| v_stack | Tensor | bfloat16 / float16 | [N, B, T, D] | Representation of deep stacked blocks (including "current partial block" stacked by the caller). |
| x | Tensor | bfloat16 / float16 | [B, T, D] | Input of the current layer (gated mixed residual branch). |
| w | Tensor | bfloat16 / float16 | [D] | Learned pseudo query vector. |
| gamma | Tensor | bfloat16 / float16 | [D] | Weight vectors for each dimension of the key path RMSNorm. |
| alpha | float | - | Scalar | Gating coefficient, domain [0.05, 0.95]. |
| epsilon | float | - | Scalar | Numerical stable term for RMSNorm, default is 1e-6, domain [1e-8, 1e-3]. |

The data types of the four tensor inputs must be consistent.

### Output

| Parameter | Shape | dtype | Description |
|---|---|---|---|
| y | [B, T, D] | Consistent with input | Aggregated layer input (result of residual replacement). |

### Supported Scope

| Dimension / Parameter | Supported values: | Remarks |
|---|---|---|
| `N`(Number of blocks, v_stack[0]) | **2 ~ 64** | When N = 1, it is not within the domain (see above); non-aligned values are valid. |
| `B`(batch,v_stack[1] / x[0]) | 1 ~ 128 | |
| `T`(Sequence length, v_stack[2] / x[1]) | 1 ~ 32768 | T = 1 for decode single-step scenarios. |
| `D`(Hidden dimensions, v_stack[3] / x[2] / w / gamma) | 256 ~ 8192 | Hotspot values {2048, 2560, 3584, 4096, 5120, 7168}; non-aligned values are valid. |
| `v_stack` Total number of elements: N·B·T·D | ≤ 2^28 | Controls the single case input to be within approximately 0.5 to GiB (bf16). |
| `alpha` | [0.05, 0.95] | Hard constraint (see domain) |
| `epsilon` | [1e-8, 1e-3] | Default is 1e-6; must be greater than 0. |
| `v_stack` Value range. | Typical [-1, 1] | Robustness variant: as low as [-1e-3, 1e-3]; as high as `[-64, 64]` (bfloat16)/ `[-32, 32]`(float16) — The upper limit is calibrated based on the reachability of the evaluation comparator (high amplitude + weighted sum internal cancellation can cause the relative difference between any two correctly implemented elements to exceed the threshold) |
| `x` Value range. | Typical [-1, 1] | Robustness variants: as low as [-1e-3, 1e-3], as high as `[-1e3, 1e3]`(Mixed branches without cancellation, high amplitude achievable) |
| `w` Value range. | Typical [-1, 1] | Robustness case includes low amplitude variants |
| `gamma` Value range. | Typical [0.5, 1.5] | Weight scale after simulated training for RMSNorm; Robustness variants as low as [0.01, 0.1], as high as `[4, 12]`(Note: The amplitude scale of the score for v remains unchanged — RMSNorm cancels the scale of v; the sharpness of the softmax distribution is driven by the gamma/w amplitude) |
| dtype | bfloat16 / float16 | Consistent with four tensors; float32 is not within the scoring range of this task |

Dimension consistency:`v_stack[1:] == x.shape`,`len(w) == len(gamma) == D`.

## 4. Accuracy Requirements

Execute according to the evaluation framework for the ecological standard thresholds of bfloat16/float16 (relative/absolute mixed errors per element)
Golden uses the above float32 for cumulative semantics; since all reductions (mean, dot product, softmax normalization,
weighted sum) are performed in float32 and N ≤ 64, D ≤ 8192, correct implementations (including block/rearranged accumulation)
can meet the standard reliably.
