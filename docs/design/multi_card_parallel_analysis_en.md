# Analysis Report on Multi-Card and Multi-Thread Parallel Evaluation Performance

## Abstract

This report provides a detailed analysis of the efficiency and accuracy of multi-card and multi-thread parallel evaluation schemes, providing data support for design proposals.

**Key Conclusions**:
- With a dual-card × 2 thread configuration, **5.02x** acceleration is achieved, with average test case time reduced from 6.80s to 1.36s.
- Performance collection accuracy is extremely high, with average differences among multiple threads **0.23%**Average difference between multiple cards **0.48%**
- All test case differences are < 5%, making them fully suitable for formal evaluation and performance baseline collection.

---

## 1. Background and Issues

### Analysis of 1.1 issues

The current evaluation system only supports single-card, single-thread execution, limiting efficiency for large-scale evaluations:
- Level1 evaluation involves 200 + operators, with an average of 20 test cases per operator
- Average time per test case is 6.8s (including warmup + profiler analysis)
- Estimated total evaluation time: 200 × 20 × 6.8 ≈ **27200 seconds (7.5 hours)**

### 1.2 goal

1. Explore the feasibility of multi-thread/multi-card parallel evaluation
2. Verify that parallel execution does not affect performance collection accuracy
3. Design the optimal parallel configuration scheme

---

## 2. Test Environment

### 2.1 hardware configuration

| Items | Configuration |
|------|------|
| Number of cards in NPU | Number of Ascend910_9362 per card in 2 |
| CPU | Multi-core processors |
| Memory | Sufficient (supporting multi-process and multi-thread) |

### 2.2 Software Configuration

| Items | Version/Configuration |
|------|----------|
| torch_npu | Supports Level1 profiler |
| Profiler Level | Level1 (47 row CSV) |
| Warmup/Repeat | 3 / 5 (median) |

### 2.3 Test Cases

- Operators: Sigmoid, Exp, Relu (Level1)
- Number of Cases: 10 - 30
- Kernel Time Range: 5 μs - 2000 μs

---

## 3 Efficiency Comparison Test

### 3.1 Testing Method

Comparison of total time consumption for different configurations on the same test set:

| Configuration | Description | Parallelism |
|------|------|--------|
| Single card, single thread | Benchmark Configuration | 1 |
| Single card × 4 threads | Single card, multi-thread | 4 |
| Dual cards × 1 threads | Multiple cards, single thread | 2 |
| Dual cards × 2 threads | Multiple cards, multi-thread (recommended) | 4 |
| Dual cards × 4 threads | Multiple cards, multi-thread (overloaded) | 8 |

### 3.2 Test Results (20 cases)

| Configuration | Number of Cases | Total Time (s) | Average (s/case) | Kernel(μs) | Acceleration Ratio |
|------|--------|-----------|--------------|------------|--------|
| Single card, single thread | 20 | 135.94 | 6.80 | 47.70 | **1.00x** |
| Single card × 4 threads | 10 | 20.21 | 2.02 | 81.21 | 6.72x* |
| Dual cards × 1 threads | 20 | 40.63 | 2.03 | 43.49 | 3.35x |
| **Dual cards × 2 threads** | **20** | **27.10** | **1.36** | **43.49** | **5.02x** |
| Dual cards × 4 threads | 20 | 37.72 | 1.89 | 43.65 | 3.60x |

*Note: Single card × 4 threads only for 10 cases, making the comparison unfair*

### 3.3 Efficiency Analysis

#### Key Findings

1. **Optimal configuration: Dual cards × 2 threads**
   - Acceleration ratio: 5.02x
   - Average time: 1.36s/case (Baseline: 6.80s)
   - Total parallelism = Number of cards × 2

2. **Excessive parallelism leads to decreased efficiency**
   - Dual cards × 4 threads only support 3.60x acceleration.
   - Reason: Excessive threads cause resource competition and increased scheduling overhead

3. **Multiple cards are superior to single cards with multiple threads**
   - Dual cards × 2 threads vs. Single cards × 4 threads
   - Multiple cards can distribute the overhead of profiler analysis

#### Efficiency curve

```text
*Acceleration Ratio*
  │
*6x│ ▲ Single card × 4 threads (Only for 10 cases)*
  │
*5x│ ■──┐ Dual cards × 2 threads (Optimal)*
  │        │
*4x│ │ Dual cards × 4 threads*
  │     ───┘───┐
*3x│ │ Dual cards × 1 threads*
  │           └
2x│
  │
*1x│─────────────────── Single card, single thread (Baseline)*
  │
  └─────────────────────*→ Parallelism*
      1    2    4    8
```

---

## 4. Performance collection accuracy verification

### 4.1 Testing Method

Comparing kernel time for three configurations on the same cases:
- Single-threaded baseline: Independent evaluator for each case
- Multi-threaded: 4 threads executed concurrently
- Multiple cards: 2 cards × 2 threads executed concurrently

Test cases: 20 cases (Sigmoid + Exp, each 10 case)

### Detailed comparison data for 4.2

| Cases | Single-thread (μs) | Multi-thread (μs) | Multi-cards (μs) | MT Difference% | MC Difference% | State |
|------|------------|------------|----------|---------|---------|------|
| L1_Sigmoid_1 | 5.18 | 5.18 | 5.18 | 0.00 | 0.00 | ✅ |
| L1_Sigmoid_2 | 19.06 | 19.06 | 19.06 | 0.00 | 0.00 | ✅ |
| L1_Sigmoid_3 | 41.98 | 41.98 | 41.98 | 0.00 | 0.00 | ✅ |
| L1_Sigmoid_4 | 195.58 | 195.58 | 195.58 | 0.00 | 0.00 | ✅ |
| L1_Sigmoid_5 | 392.85 | 392.85 | 392.85 | 0.00 | 0.00 | ✅ |
| L1_Sigmoid_6 | 5.62 | 5.36 | 5.36 | 4.63 | 4.63 | ✅ |
| L1_Sigmoid_7 | 5.22 | 5.22 | 5.42 | 0.00 | 3.83 | ✅ |
| L1_Sigmoid_8 | 5.88 | 5.88 | 5.88 | 0.00 | 0.00 | ✅ |
| L1_Sigmoid_9 | 141.02 | 141.02 | 139.52 | 0.00 | 1.06 | ✅ |
| L1_Sigmoid_10 | 5.30 | 5.30 | 5.30 | 0.00 | 0.00 | ✅ |
| L1_Exp_1 | 25.80 | 25.80 | 25.80 | 0.00 | 0.00 | ✅ |
| L1_Exp_2 | 39.98 | 39.98 | 39.98 | 0.00 | 0.00 | ✅ |
| L1_Exp_3 | 312.96 | 312.96 | 312.96 | 0.00 | 0.00 | ✅ |
| L1_Exp_4 | 1962.46 | 1962.46 | 1962.46 | 0.00 | 0.00 | ✅ |
| L1_Exp_5 | 1256.95 | 1256.95 | 1256.95 | 0.00 | 0.00 | ✅ |
| L1_Exp_6 | 32.30 | 32.30 | 32.30 | 0.00 | 0.00 | ✅ |
| L1_Exp_7 | 32.18 | 32.18 | 32.18 | 0.00 | 0.00 | ✅ |
| L1_Exp_8 | 26.92 | 26.92 | 26.92 | 0.00 | 0.00 | ✅ |
| L1_Exp_9 | 1445.11 | 1445.11 | 1445.11 | 0.00 | 0.00 | ✅ |
| L1_Exp_10 | 26.68 | 26.68 | 26.68 | 0.00 | 0.00 | ✅ |

### 4.3 Statistical Summary

| Metrics | Multi-thread | Multi-cards |
|------|--------|------|
| Average Difference | **0.23%** | **0.48%** |
| Maximum Difference | 4.63% | 4.63% |
| Fully Consistent Cases | 19/20 | 17/20 |
| Cases with Difference > 1% | 1/20 | 3/20 |

### 4.4 Accuracy Analysis

#### Distribution of Differences between Multi-cards

```text
*Difference Distribution (20 Cases)*
  │
  │  *████████████████████ 0% Difference (17 Cases)*
  │
  │  *█ 1 - 2% Difference (1 Cases)*
  │
  │  *██ 3 - 5% Difference (2 Cases)*
  │
  │  ───────────────────── *Difference > 5% (0 Cases)*
  │
  └─────────────────────────────*→ Range of Differences*
      0%    1%    3%    5%    10%
```

#### Cause Analysis of Differences

| Cases | Differences | Cause Analysis |
|------|------|----------|
| L1_Sigmoid_6 | 4.63% | Small kernel (5 μs), sensitive to measurement fluctuations |
| L1_Sigmoid_7 | 3.83% | Small kernel, minor impact on concurrent scheduling |
| L1_Sigmoid_9 | 1.06% | Normal measurement fluctuations (141 μs → 139 μs) |

**Key Insights**: The differences are mainly concentrated in **Small kernel cases**(< 10 μs), reason:
- Profiler accuracy limit
- Slight fluctuations in NPU concurrent scheduling
- Inherent bias in median statistics

#### Conclusion

✅ **Accuracy verification passed**

- Average difference < 1%, considered extremely high accuracy
- Maximum difference < 5%, within normal fluctuation range
- For large kernel scenarios (> 100 μs), difference is almost 0
- Multithreading/multi-card parallelism**Does not affect performance capture accuracy**

---

## 5. Design scheme

### 5.1 architecture design

```text
┌─────────────────────────────────────────────────────────────┐
│                    MultiCardEvaluator                        │
│  *(Coordinator: detecting number of cards, task allocation, summarizing results) │*
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  ┌──────────────────┐    ┌──────────────────┐               │
│  │   CardWorker 0   │    │   CardWorker 1   │  ...          │
│  │   (NPU:0)        │    │   (NPU:1)        │               │
│  ├──────────────────┤    ├──────────────────┤               │
│  │ ThreadPool       │    │ ThreadPool       │               │
│  │  └─ Thread 1     │    │  └─ Thread 1     │               │
│  │  └─ Thread 2     │    │  └─ Thread 2     │               │
│  │  └─ Thread N     │    │  └─ Thread N     │               │
│  │      ↓           │    │      ↓           │               │
│  │  Evaluator       │    │  Evaluator       │               │
│  │  (device_id=0)   │    │  (device_id=1)   │               │
│  └──────────────────┘    └──────────────────┘               │
│                                                              │
└─────────────────────────────────────────────────────────────┘
```

### Core components of 5.2

#### CardWorker

Working units for each card:
- Independent `ThreadPoolExecutor`
- Independent per-thread `Evaluator`(Settings `device_id`)
- To avoid resource competition between profiler and warmup

#### MultiCardEvaluator

Coordinator:
- Automatically detects number of NPU cards
- Task allocation (round_robin / by_operator)
- Result summarization

### 5.3 configuration parameters

> **Note**The following parameters are from the early design proposal of this report and are used only for historical reference.**Actual implementation parameters and naming can be found in `src/kernel_eval/cli.py` and [quick_start.md](../guide/quick_start_en.md)**, Brief description:
> - None `--multi-card` Switch; changed to "not specified" `--device-id`"Automatically enter multi-card mode"
> - `--max-cards`: Not implemented (automatically detects all available NPU cards)
> - `--threads-per-card` → Actually `--processes-per-card`(Process rather than thread, to avoid resource competition between GIL and profiler)
> - `--task-strategy`: Not converted into CLI switch; currently by `ProcessPoolCoordinator` Internal decision

| Parameter | Type | Default | Description |
|------|------|--------|------|
| `--multi-card` | bool | False | Whether to enable multi-card parallelism |
| `--max-cards` | int | 0 | Maximum number of cards used (0 = automatically detected) |
| `--threads-per-card` | int | 2 | Number of threads per card |
| `--task-strategy` | str | round_robin | Task allocation strategy |

### 5.4 task allocation strategy

#### Round Robin (Polling)

```text
*Test sequence: [C1, C2, C3, C4, C5, C6, C7, C8]*
*Card allocation for 2: [C1, C3, C5, C7] → Card 0*
           [C2, C4, C6, C8] → Card 1
```

- Advantage: Load balancing
- Disadvantage: The use cases of the same operator are scattered.

#### By Operator

```text
*Operator grouping: Sigmoid: [C1-C10], Exp: [C11-C20]*
*Card allocation for 2: Sigmoid → Card 0*
           Exp → Card 1
```

- Advantage: Reduces operator loading overhead
- Disadvantage: Possible unbalanced load

### Recommended optimal configuration for 5.5

| Number of cards | Optimal number of threads | Total parallelism | Expected acceleration ratio | Remarks |
|------|------------|----------|------------|------|
| 1 | 4 | 4 | ~3.7x | Single-card scenario |
| **2** | **2** | **4** | **~5.0x** | **Recommended configuration** |
| 4 | 2 | 8 | ~6-8x | Multi-GPU Scenario |

**Core Principles**: Total parallelism ≈ Number of cards × 2

---

## 6. Key Implementation Points

### Key Implementations of 6.1

1. **Independent Threads for Evaluators**

   ```python
   def get_evaluator(self):
       thread_id = threading.get_ident()
       if thread_id not in self._evaluators:
           config = copy_config(self.base_config)
           config.device_id = self.device_id  # Setting GPU Numbers
           self._evaluators[thread_id] = Evaluator(config)
       return self._evaluators[thread_id]
   ```

2. **Isolation of Profiler Directories**
   - Independent Profiler Output Directories for Each Evaluator
   - Avoiding Parsing Conflicts and Data Confusion

3. **Warmup Preprocessing**
   - Uniform Cache Clearing for All GPUs Before Evaluation
   - Avoiding Competition During Warmup in Concurrency

### 6.2 Precautions

| Problem. | Solutions |
|------|----------|
| Profiler Parsing Conflicts | Independent Directories for Each Evaluator |
| Warmup Competition | Uniform Warmup Before Evaluation |
| Increased Memory Usage | Timely Cleaning and Control of Thread Count |
| Small Kernel Fluctuations | Accepting Differences < 5% |

---

## 7. Validation Plan

### Current Entrance of 7.1

`test_thread/*.py` This is a temporary script name from the design research phase, not delivered with the current repository. Currently, unified evaluation entrances are used for multi-GPU/process control; fixed candidate, task suite, seed, and report directories are required for comparison between solutions, and it cannot be claimed that the following commands reproduce historical measurement values:

```bash
bash scripts/run_evaluation.sh --source-dir generated_project --processes-per-card 2
bash scripts/run_test.sh ut
```

The original comparison of accuracy and performance per case needs to be organized separately based on the current report. Appendix `test_thread` File names are only retained as indexes for historical experimental data, not as executable entrances.

---

## 8. Conclusions and Recommendations

### Core Conclusions of 8.1

1. **Significant improvement in efficiency**
   - Dual cards × 2 threads:**5.02x** Acceleration
   - Estimated full evaluation: 7.5 hours → **1.5 hours**

2. **Accuracy is completely reliable**
   - Average difference < 1%
   - Maximum difference < 5%
   - Does not affect performance baseline collection

3. **Optimal configuration is clear**
   - Total parallelism = Number of cards × 2
   - Dual cards × 2 threads are recommended configuration

### Implementation suggestions for 8.2

| Stage | Recommended |
|------|------|
| Short term | Deploy to evaluation script, supports CLI parameters |
| Medium term | Integrate into `Evaluator.evaluate_from_source()` |
| Long term | Supports dynamic load balancing, resume evaluation from breakpoints |

### Risk assessment for 8.3

| Risks | Level | Countermeasures |
|------|------|----------|
| Small Kernel Fluctuations | Low | Accepting Differences < 5% |
| Increased Memory Usage | Low | Control thread count, clean up in time |
| Profiler Parsing Conflicts | Low | Isolated in independent directories |

---

## Appendix

### A. List of test scripts

| Scripts | Functionality |
|------|------|
| `test_thread/baseline_single.py` | Single-threaded benchmark tests |
| `test_thread/multi_thread.py` | Multithreaded Testing |
| `test_thread/multi_card_eval.py` | Multi-GPU Parallel Testing |
| `test_thread/precision_comparison.py` | Accuracy Comparison Testing |
| `test_thread/generate_precision_report.py` | Generation of Accuracy Report |

### B. Test Data Files

| File | Content |
|------|------|
| `test_thread/baseline_result.json` | Single-Thread Benchmark Data |
| `test_thread/multi_thread_result.json` | Multithreaded Test Data |
| `test_thread/multi_card_result.json` | Multi-GPU Test Data |
| `test_thread/precision_comparison.json` | Accuracy Comparison Data |
| `test_thread/precision_report.json` | Summary of Accuracy Report |

### C. References

- `docs/design/evaluator_design.md` - Evaluation Designer Document
- `docs/design/perf_collection_design.md` - Performance Collection Design Document
- `test_thread/MULTI_CARD_SUMMARY.md` - Summary of Multi-GPU Solutions
