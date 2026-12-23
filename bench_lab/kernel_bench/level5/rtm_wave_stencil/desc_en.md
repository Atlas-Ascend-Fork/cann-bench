# RtmWaveStencil Operator API

## 1. Operator Overview

Reverse Time Migration (RTM): Core kernel for forward/backward wavefield propagation. Two-dimensional acoustic wave equation.

$$
\frac{\partial^2 p}{\partial t^2} = v^2 \nabla^2 p
$$

Explicit time stepping: Spatially, 8 order central difference discrete Laplace operator; temporally, 2 order leapfrog format. Simplified Cerjan-type sponge absorption boundary (pointwise attenuation factor). $g \le 1$). For each shot, RTM runs one forward propagation and one reverse-time propagation, then forms the image by cross-correlating them. Wavefield propagation accounts for more than 90% of the total migration computation. The same kernel computes gradients in full waveform inversion (FWI). Industrial-scale migration is highly sensitive to per-shot wavefield throughput. High-order stencil time stepping is a representative bandwidth-limited workload in HPC.

**Main Use Cases**:
- Pre-stack Depth Migration (RTM imaging) for oil/gas exploration, this kernel is shared for forward and inverse time propagation
- Full waveform inversion (FWI): forward simulation and adjoint wavefield calculation
- Explicit time advancement loads for wave equation simulations, ultrasonic imaging, etc.

**Operator Characteristics**:
- Difficulty level: L5 (FusedComposite). The first high-order stencil time stepping mechanism operator in the task suite
- Five inputs (p_prev, p_curr, velocity, damp_x, damp_z) + three attributes (num_steps, dt, dx), two outputs (final two time slices)
- Each step involves the use of 8 staggered stencils (17 points), point-level scaling of the velocity field, leapfrog-based time updates, and sponge-like decay effects.
- Numerical boundedness guaranteed by case-based generation of CFL constraints $v_{\max} \cdot dt / dx \le 0.4$(This format has a maximum 2D stability limit.) $\approx 0.5546$, see § 2), under any random input satisfying CFL, the field value within 64 steps is bounded (numerically verified)

**Why L5**(About 2 times more difficult than L4/FusedComposite):
- **Correctness ≠ speed**According to the § 2 formula, by step-by-step translation (reading the entire field, calculating the stencil, writing the entire field), the correct result can be obtained. However, each step involves 4 full-field tensors being traversed HBM times (reading p_prev / p_curr / velocity, writing p_next). Each point requires approximately 25 floating-point operations and about 16 bytes of memory access. num_steps (up to 64) traversals of the entire field result in a total memory access increase of 64 times—performance can only be anchored at a simple baseline (expected score ~ 0.5 level). The performance bottleneck lies in the temporal dimension: multiple time steps share on-chip resident data (temporal blocking) to reduce memory access from "every step the entire field" to "one block, one in and one out." The 8 stencil width of 4 creates a halo effect that requires cross-core exchanges of wavefield edges between adjacent blocks, and the dependency cone gradually expands. The balance between the depth of temporal blocking and the exchange overhead is the core engineering problem of this algorithm (here only the domain algorithm concepts are named; the implementation scheme is not limited).
- **Implement specifications rather than overly visible tests**: Hide the specification dimensions that do not cover public use cases in the evaluation set (extreme aspect ratios of Nz ≠ Nx, all prime dimensions, num_steps with odd numbers (parity traps in double-buffered scrolling), v constant/narrow band range, damp in one direction as 0, CFL top boundary, large/broad wave field values, etc.). Each convention defined point by point (the timing of halo setting to 0, the position of g's effect, the position where the coefficient is divided by dx², the output being "final two time slices") will be individually verified.
- **Many and irregular items**: The 17-point cross-shaped stencil has 5 coefficients. Apply pointwise scaling by the squared velocity, a 1D×1D broadcast sponge factor, a fixed zero boundary of width 4, and rolling two-time-slice output. Hidden cases detect errors in the order or broadcast dimensions.
- **Errors accumulate with the number of steps.**64: The step time chain on fp32 has a gradually increasing rounding error (verified in § 4). The accuracy of intermediate quantities and the management of the summation order directly determine whether the standards are met.

## 2. Operator Definition

### Spatial discretization (centered difference of 8 order)

One-dimensional second-order derivative 8 order center difference coefficient (standard Taylor expansion coefficient, source: Fornberg 1988 general difference coefficient algorithm's 8 order special case):

| $c_0$ | $c_1$ | $c_2$ | $c_3$ | $c_4$ |
|---|---|---|---|---|
| $-205/72$ | $8/5$ | $-1/5$ | $8/315$ | $-1/560$ |

**The coefficient has been numerically verified.**: For a parsed function $\sin(kx)$ Applying this stencil, compared with... $-k^2\sin(kx)$ When grid densification is performed, errors converge at the 8 order (fp64 measured convergence order 7.66 / 7.91 / 7.98, 2D Laplace product function measured 7.92 / 7.98).

Two-dimensional Laplace (z/x same spacing) $dx$):

$$
\mathrm{lap}[i,j] = \frac{1}{dx^2}\left( 2c_0\, p[i,j] + \sum_{k=1}^{4} c_k \big( (p[i\!-\!k,j] + p[i\!+\!k,j]) + (p[i,j\!-\!k] + p[i,j\!+\!k]) \big) \right)
$$

### Time stepping and sponge attenuation

$$
p_{\text{next}} = \big( 2\, p_{\text{curr}} - p_{\text{prev}} + (v \cdot dt)^2 \cdot \mathrm{lap} \big) \cdot g,
\qquad
g[i,j] = \frac{1}{1 + \text{damp\_z}[i] + \text{damp\_x}[j]}
$$

$g$ Is a simplified Cerjan-type sponge attenuation (Cerjan et al. 1985 exponential attenuation under small attenuation coefficients, first-order rational approximation): The damp profile is usually non-zero only near the boundary, but**Any random profile is a valid input.** ($g \le 1$ Always holds, only enhancing the attenuation.

### Boundaries and scrolling

- **Fixed zero boundary**:$p$ has its outermost 4 layers (the halo of stencil half-width) always set to 0. Zeroing is part of the operator's semantics: before the first step, set the outermost 4 layers of p_prev / p_curr to 0, regardless of the supplied values. After each update, set the outermost 4 layers of p_next to 0. The halo always stays 0 so the interior stencil never reads undefined values.
- **Scrolling**:$p_{\text{prev}} \leftarrow p_{\text{curr}}$,$p_{\text{curr}} \leftarrow p_{\text{next}}$Repeat num_steps times.
- **Output**: The final two time slices are (p_out_prev, p_out_curr). $t + \text{num\_steps} - 1$ and $t + \text{num\_steps}$ The wave field at the moment (leapfrog advancement requires two time slices, outputting two slices for seamless continuation of the framework)

### CFL stability constraints (case generation ensures)

The upper limit of von Neumann stability for this format is determined by the 2D spectral radius of the stencil: One-dimensional symbols take $|c_0 - 2c_1 + 2c_2 - 2c_3 + 2c_4| = 6.5016$, 2D coefficients $13.0032$, stability conditions $(v\,dt/dx)^2 \le 4/13.0032$, that is

$$
\text{CFL} = \frac{v_{\max}\, dt}{dx} \le 0.5546
$$

All evaluation cases meet the more conservative requirements. $v_{\max} \cdot dt / dx \le 0.4$ ($v_{\max}$ Take the upper bound of the case velocity range. Leave a margin so that the field values within the 64 steps are bounded under any random velocity field/initial wave field (fp64 measurement: damp = 0, CFL = 0.4, random v, 64 step size ≤ 11 times the initial step size, no growth or divergence). The operator is not responsible for violations of the CFL input conditions.

### Performance barriers (why naive implementations can only target the baseline)

Step-by-step memory access pattern: Read p_prev / p_curr / velocity for three fields per step, write p_next for one field per step (approximately 16 B/point/step), with approximately 25 floating-point operations per point. The operator performs ~1.5 flops/B—typical bandwidth limitation; num_steps steps = num_steps round-trips of HBM fields, with no data reuse. Barriers exist in two areas:**Temporal blocking (allowing the continuously advancing wave field blocks on the chip to spread over multiple time steps, reducing the need for round-trips)**(Temporal blocking—allowing the wave field blocks resident on the chip to advance continuously over multiple time steps, spreading the full field over multiple passes) and **The dependency cone of the semi-wide 8 expands over time, balancing between redundant calculations/exchanges. Only domain algorithm concepts are named here; the specific mapping methods are not limited.**(The dependency cone of the half-width 4 gradually expands with time, balancing block depth with redundant computation/exchange rates). Only the domain algorithm concepts are mentioned here; the specific mapping methods are not limited.

## 3. API Specification

### Prototype

```python
rtm_wave_stencil(Tensor p_prev, Tensor p_curr, Tensor velocity, Tensor damp_x, Tensor damp_z, int num_steps, float dt, float dx) -> (Tensor p_out_prev, Tensor p_out_curr)
```

### Input Parameters

| Parameter | Type | Required | dtype | shape | Description |
|------|------|------|-------|-------|------|
| p_prev | Tensor | Yes | float32 | [B, Nz, Nx] | The wave field at time slice t - 1, with the outermost 4 circle set by the operator to 0. |
| p_curr | Tensor | Yes | float32 | [B, Nz, Nx] | The wave field at time slice t: the outermost 4 ring is set by the operator to 0 |
| velocity | Tensor | Yes | float32 | [B, Nz, Nx] | Medium sound velocity field, unit m/s (evaluation range [1500, 4500]) |
| damp_x | Tensor | Yes | float32 | [Nx] | Spatiotemporal attenuation profile of the sponge layer in the x direction (evaluation range [0, 0.05]) |
| damp_z | Tensor | Yes | float32 | [Nz] | Spatiotemporal attenuation profile of the sponge layer in the z direction (evaluation range [0, 0.05]) |
| num_steps | int | Yes | - | Scalar | Number of time steps (evaluation range 1 ~ 64) |
| dt | float | Yes | - | Scalar | Time step length, unit s (evaluation range [2e-4, 8e-4]) |
| dx | float | Yes | - | Scalar | Grid spacing, unit: m, same spacing for z/x (Evaluation range: [5, 20]) |

### Output

| Name | dtype | shape | Description |
|------|-------|-------|------|
| p_out_prev | float32 | [B, Nz, Nx] | Final time slice: t+ num_steps - 1 (Outer 4 circle covers 0) |
| p_out_curr | float32 | [B, Nz, Nx] | Final time slice: t+ num_steps (Outer 4 circle covers 0) |

### Data Types

| p_prev/p_curr/velocity/damp_x/damp_z dtype | Output dtype | Internal calculations. |
|---|---|---|
| float32 | float32 | fp32 |

### Constraints

- The dtype of five Tensor inputs must be consistent (float32)
- The shape of p_prev / p_curr / velocity must be identical ([B, Nz, Nx]); damp_x length = Nx, damp_z length = Nz
- The outermost 4 circle sets 0 as the operator semantics: before the first step, set both input time slices to 0; after each step update, set p_next to 0.
- Constraints on CFL $v_{\max} \cdot dt / dx \le 0.4$ Guaranteed by case generation ($v_{\max}$ = upper bound of velocity range); Operator is not responsible for inputs that violate CFL
- num_steps ≥ 1; When num_steps is odd, the rolling parity of the two output time slices differs from even steps (Double-buffer implementation must handle this correctly)
- Output must be contiguous tensors

### Supported Scope

| Dimension / Parameter | Range | Remarks |
|---|---|---|
| `B`(Batch, number of shells) | 1 ~ 8 | cases.csv measured for 1 to 8 |
| `Nz` × `Nx`(Grid) | 64 ~ 1024 (Per dimension) | Measured 64² ~ 1024² for cases.csv, including non-square and prime dimensions |
| `num_steps` | 1 ~ 64 | cases.csv measured against 1 / 4 / 16 / 64 |
| `dt` | [2e-4, 8e-4] s | attr |
| `dx` | [5, 20] m | attr |
| `p_prev` / `p_curr` Value range. | [-1, 1] | Conventional random range; Hidden cases include [-10, 10] and small values |
| `velocity` Value range. | [1500, 4500] m/s | Physical range (Water flow ~ 1500 to Salt Dunes/Rock ~ 4500); Hidden cases include constants and narrow range values |
| `damp_x` / `damp_z` Value range. | [0, 0.05] | Any random profile is valid |
| dtype | float32 | All cases |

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

The error in the time stepping chain (num_steps to longest 64) accumulates with the number of steps, and since the wave field is an oscillating field with continuous zero-crossings, the absolute error is uniformly distributed across the field, while the relative error peaks near the zero-crossings (similar to batched_svd/dqmc_hubbard_greens; this is handled by the evaluation framework's small-value/compensation-based standards, with a native reference of plain golden). The threshold is determined through actual testing by the evaluation framework checker: independent fp32 paths (implemented with different summation orders) vs fp64 oracle, calibrated for 14 group configurations × 3 to 6 draws. The checker confirms all pass results, with normal value MERE ≤ 3.2e-5, and peaks in normal value MARE ≤ 4e-2:

| Data Types | FLOAT32 |
|----------|---------|
| **Pass Threshold** | 0.02 |

When the average relative error MERE < Threshold, and the maximum relative error MARE < 10 * Threshold, it is considered passed. The MERE margin should be ≥ 600x; actual discrimination performance: 2 stage stencil implementation results in MERE = 2.9, missing multiplication sponge factor MERE = 20, and there is a significant difference of 2 or more from the threshold—relaxing the threshold does not reduce discrimination performance. Case space constraints: the upper limit of wave field values is ±10 (when ±100, the zero-crossing relative error spikes are too large due to draw fluctuations; this corner point is not within the case space).

## 5. Standard Golden Code

```python
import torch
from typing import Tuple

# The central difference second-order derivative coefficient of 8 order (standard Taylor expansion coefficient, see desc § 2 table; numerical verification shows convergence of 8 order)
_FD8_C0 = -205.0 / 72.0
_FD8_CK = (8.0 / 5.0, -1.0 / 5.0, 8.0 / 315.0, -1.0 / 560.0)
_HALO = 4


def _zero_halo(p):
    """Sets the outermost 4 circle (stencil halo) to 0 (modified and returned in situ)."""
    p[..., :_HALO, :] = 0
    p[..., -_HALO:, :] = 0
    p[..., :, :_HALO] = 0
    p[..., :, -_HALO:] = 0
    return p


def _rtm_wave_stencil_core(p_prev, p_curr, velocity, damp_x, damp_z,
                           num_steps, dt, dx, compute_dtype):
    """Core computation: Execute num_steps steps and 8 orders with compute_dtype accuracy using the stencil method."""
    pp = _zero_halo(p_prev.to(compute_dtype).clone())      # [B, Nz, Nx]
    pc = _zero_halo(p_curr.to(compute_dtype).clone())      # [B, Nz, Nx]
    v = velocity.to(compute_dtype)
    dz = damp_z.to(compute_dtype)                          # [Nz]
    dxp = damp_x.to(compute_dtype)                         # [Nx]

    # The sponge attenuation factor g[i,j] = 1 / (1 + damp_z[i] + damp_x[j]), broadcast to [Nz, Nx]
    g = 1.0 / (1.0 + dz.unsqueeze(-1) + dxp.unsqueeze(0))
    v_dt_sq = (v * dt) ** 2                                # [B, Nz, Nx]
    dx2 = dx * dx

    for _ in range(num_steps):
        # 8 stepped fork-shaped stencil: lap = 2 * c0 * p + Σ_k c_k *((p[i-k] + p[i+k]) + (p[j-k] + p[j+k]))
        # The halo is always 0. The loop values of roll all fall within the halo, and each step is followed by 0, without contaminating the inner point.
        lap = (2.0 * _FD8_C0) * pc
        for k, ck in enumerate(_FD8_CK, start=1):
            lap = lap + ck * (
                (torch.roll(pc, k, dims=-2) + torch.roll(pc, -k, dims=-2))
                + (torch.roll(pc, k, dims=-1) + torch.roll(pc, -k, dims=-1))
            )
        pn = (2.0 * pc - pp + (v_dt_sq * lap) / dx2) * g
        _zero_halo(pn)
        pp, pc = pc, pn
    return pp.contiguous(), pc.contiguous()


def rtm_wave_stencil(
    p_prev: torch.Tensor,
    p_curr: torch.Tensor,
    velocity: torch.Tensor,
    damp_x: torch.Tensor,
    damp_z: torch.Tensor,
    num_steps: int,
    dt: float,
    dx: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Golden reference for RTM and 8 orders of acoustic stencils (plain golden = bench: calculated with fp32)

    Args:
        p_prev: Wavefield at time slice t of [B, Nz, Nx] compared to 1 (operator sets the outermost 4 ring to 0 first)
        p_curr: Wavefield at time slice t of [B, Nz, Nx] (operator sets the outermost 4 ring to 0 first)
        velocity: Medium sound velocity field of [B, Nz, Nx] (evaluation range: [1500, 4500] m/s)
        damp_x: X-direction attenuation profile of [Nx] sponge layer (evaluation range: [0, 0.05], any random profile is valid)
        damp_z: Z-direction attenuation profile of [Nz] sponge layer (evaluation range: [0, 0.05], any random profile is valid)
        num_steps: Number of time steps (evaluation value: 1 ~ 64)
        dt: Time step length, in seconds (evaluation range: [2e-4, 8e-4]; case ensures v_max *dt/dx ≤ 0.4)
        dx: Spatial grid spacing, in meters (evaluation range: [5, 20], same spacing for z/x)

    Returns:
        p_out_prev: [B, Nz, Nx] final time tablet + num_steps - 1, dtype corresponds to p_prev
        p_out_curr: [B, Nz, Nx] final time tablet + num_steps, dtype corresponds to p_prev
    """
    p_out_prev, p_out_curr = _rtm_wave_stencil_core(
        p_prev, p_curr, velocity, damp_x, damp_z,
        int(num_steps), float(dt), float(dx), torch.float32)
    return p_out_prev.to(p_prev.dtype), p_out_curr.to(p_prev.dtype)


def rtm_wave_stencil_oracle(
    p_prev: torch.Tensor,
    p_curr: torch.Tensor,
    velocity: torch.Tensor,
    damp_x: torch.Tensor,
    damp_z: torch.Tensor,
    num_steps: int,
    dt: float,
    dx: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Oracle (g): dtype-agnostic, computation accuracy follows input (fp64_cpu corresponds to fp64 true value), not hard-coded.float()"""
    return _rtm_wave_stencil_core(
        p_prev, p_curr, velocity, damp_x, damp_z,
        int(num_steps), float(dt), float(dx), p_prev.dtype)
```

## 6. Additional Information

### Examples

```python
import torch

B, Nz, Nx = 2, 512, 512

p_prev = torch.rand(B, Nz, Nx, dtype=torch.float32, device="npu") * 2 - 1
p_curr = torch.rand(B, Nz, Nx, dtype=torch.float32, device="npu") * 2 - 1
velocity = torch.rand(B, Nz, Nx, dtype=torch.float32, device="npu") * 3000 + 1500
damp_x = torch.rand(Nx, dtype=torch.float32, device="npu") * 0.05
damp_z = torch.rand(Nz, dtype=torch.float32, device="npu") * 0.05

p_out_prev, p_out_curr = rtm_wave_stencil(p_prev, p_curr, velocity, damp_x, damp_z,
                                          num_steps=16, dt=4e-4, dx=10.0)
# The output shapes are all [B, Nz, Nx]. CFL = 4500 * 4e-4 / 10 = 0.18 ≤ 0.4
```

### Properties that can be used for self-checking (all numerically verified)

- **FD convergence order**: stencil operation $\sin(kx)$ The error of the second derivative converges to the order of 8 (measured 7.66 → 7.98)
- **Full-form convergence**: Analytical solution of standing wave in homogeneous medium $\sin(\pi x/L)\sin(\pi z/L)\cos(\omega t)$ ($\omega = v\pi\sqrt{2}/L$Under this condition, when the CFL ratio of refinement is fixed, the internal error converges with time at the 2 order (measured 2.15/2.08; the spatial 8 order error is much lower than the temporal one)
- **Energy is bounded**damp= 0, CFL = 0.4 top boundary, random velocity field, 64 step size value is bounded (measured value ≤ 11 times the initial amplitude)
- **Decay is monotonic**: When the upper bound of damp is taken, the amplitude at any time is less than the same input result with damp = 0.
- **Single-step degradation**When num_steps = 1, p_out_prev = p_curr after setting the halo to zero, and p_out_curr = the result of single-step manual calculation.
- **Zero-input fixed point**When p_prev = p_curr = 0, the output is always 0.

### References

- Baysal, E., Kosloff, D. D., Sherwood, J. W. C. (1983). "Reverse time migration". Geophysics 48 (11) (Source of RTM method)
- Cerjan, C., Kosloff, D., Kosloff, R., Reshef, M. (1985). "A nonreflecting boundary condition for discrete acoustic and elastic wave equations". Geophysics 50 (4) (Sponge absorption boundary)
- Fornberg, B. (1988). "Generation of finite difference formulas on arbitrarily spaced grids". Mathematics of Computation 51 (184) (Higher-order difference coefficients)
- Virieux, J., Operto, S. (2009). "An overview of full-waveform inversion in exploration geophysics". Geophysics 74 (6) (FWI scenario)
- Micikevicius, P. (2009). "3D finite difference computation on GPUs using CUDA". GPGPU - 2 (Higher-order stencil time stepping memory wall and halo analysis)
