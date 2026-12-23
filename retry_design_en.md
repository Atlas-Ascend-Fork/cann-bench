# Design retry mechanism for TaskUnit

## Target
When a case in TaskUnit gets stuck due to hardware issues, reissue TaskUnit, skip failed cases, and rerun remaining cases.

## Core Features

### 1. TaskUnit Level of Retry
- Automatically resume completed cases (utilizing existing data) `_try_recover_partial_results`)
- Reissue TaskUnit containing failed cases
- Automatically select different NPU cards to avoid problematic hardware

### 2. Case-level Fault Isolation
**Key Issues**: There are cases where the process gets stuck repeatedly, causing resource waste.

**Solutions**:
- Track the number of failures for each case
- Identify cases that have failed multiple times (≥ 2 times)
- Automatically exclude these problematic cases during subsequent retries
- The remaining healthy cases are packaged into a TaskUnit for continued execution

**Workflow**:

```text
*Initial: TaskUnit (Cases 1 - 10, Card0) → Case 6 freezes*
         *Successful: 1 - 5, Failed: 6 - 10*

*Retry 1: TaskUnit (Cases 6 - 10, Card1) → Case 6 freezes again*
         *Successful: 7 - 10, Failed: 6 (Failure count = 2)*

*Retry 2: Detected that Case 6 has failed 2 times, exclude Case 6*
         *Only retry the remaining failed cases (No need to retry in this example)*

*Final: ✅ Cases 1 - 5, 7 - 10 successful ❌ Case 6 failed*
```

### 3. Device Visibility Mapping (Fixing review issues)

**Problem.**: task.device_id is a logical index (0, 1, 2...), which can be written directly.`ASCEND_RT_VISIBLE_DEVICES`Can lead to incorrect card pointing in restricted visibility scenarios.

**Scenario Example**:

```text
*Parent process: ASCEND_RT_VISIBLE_DEVICES = 6, 7*
*task.device_id = 0 (Logical index)*

*Incorrect approach: Sub-process ASCEND_RT_VISIBLE_DEVICES = 0 → Actually runs on physical card 0 ❌*
*Correct approach: Sub-process ASCEND_RT_VISIBLE_DEVICES = 6 → Actually runs on physical card 6 ✅*
```

**Solutions**:
- Parse the list of physical devices from the parent process's environment variables
- Map task.device_id (Logical index) to a physical device number
- The sub-process uses the physical device number to ensure it runs on the correct card

**Implementation**:

```python
# Parse the devices visible to the parent process: "6, 7" → ['6', '7']
visible_tokens = _visible_device_tokens_from_env(env)

# Map logical index to physical device: Logical 0 → Physical '6', Logical 1 → Physical '7'
physical_device = visible_tokens[task.device_id]

# The sub-process uses the physical device number
env['ASCEND_RT_VISIBLE_DEVICES'] = physical_device
```

## Configuration options

```python
@dataclass
class ProcessConfig:
    max_retries: int = 1                         # Maximum number of retries (0 = disabled)
    retry_on_timeout: bool = True                # Whether to retry after timeout
    retry_on_oom: bool = True                    # Whether to retry OOM
    retry_on_failure: bool = True                # Whether to retry if the sub-process encounters an exception
    exclude_repeatedly_failed_cases: bool = True # Exclude cases of multiple failures
```

**Examples**:

```python
# Default configuration (recommended)
config = ProcessConfig(max_retries=1)

# Completely disable retries
config = ProcessConfig(max_retries=0)

# Selective retries
config = ProcessConfig(
    max_retries=2,
    retry_on_timeout=True,
    retry_on_oom=True,
    retry_on_failure=False,  # Do not retry if the process crashes
)

# Disable case isolation (Retry all failed cases)
config = ProcessConfig(
    max_retries=2,
    exclude_repeatedly_failed_cases=False,
)
```

## Data structure

```python
@dataclass
class TaskUnit:
    operator: str
    rel_path: str
    cases: List[CaseSpec]
    device_id: int                    # Logical device indices (0, 1, 2...)
    retry_count: int = 0              # Current number of retries
    excluded_devices: set = None      # Set of excluded devices for ID
    parent_task_id: str = None        # Parent task ID (for tracking)
```

## Core logic

### Mapping of device visibility

```python
def _visible_device_tokens_from_env(env):
    """List of physical devices visible to parse parent processes"""
    for var in _DEVICE_VISIBILITY_ENV_VARS:
        raw = env.get(var, "")
        tokens = [t.strip() for t in raw.split(",") if t.strip()]
        if tokens and not any(t.lower() in {"all", "none"} for t in tokens):
            return tokens
    return []

def _physical_device_token_for_task(task, env):
    """Map Logic device_id token as a physical device"""
    visible_tokens = _visible_device_tokens_from_env(env)
    if visible_tokens and 0 <= task.device_id < len(visible_tokens):
        return visible_tokens[task.device_id]
    return str(task.device_id)
```

### Retry Logic

```python
# 1. Maintain case failure count
case_failure_count: Dict[str, int] = defaultdict(int)

# 2. Determine whether to retry after task execution fails
if should_retry and failed_cases:
    # Update failure count
    for case in failed_cases:
        case_failure_count[case.get_case_id_str()] += 1

    # Filter cases that have failed multiple times
    cases_to_retry = [
        c for c in failed_cases
        if case_failure_count[c.get_case_id_str()] < 2
    ]

    # Create retry tasks
    if cases_to_retry:
        retry_task = TaskUnit(
            operator=task.operator,
            cases=cases_to_retry,
            device_id=new_device,
            retry_count=task.retry_count + 1,
            excluded_devices=task.excluded_devices | {task.device_id},
        )
        retry_queue.append(retry_task)
```

### _select_device_for_retry()

```python
def _select_device_for_retry(original_device, excluded_devices, healthy_cards):
    """Select Devices, Prefer Unfailed Cards"""
    available = [d for d in healthy_cards if d not in excluded_devices]
    return available[0] if available else original_device
```

## Log output

```text
*[INFO] Retry strategy: Maximum retries 1 times (timeout= True, oom= True, failure= True)*

*[WARN] TaskUnit attention@ Card2 timeout (600s)*
*[INFO] attention: Restore 5 completed cases after timeout, combine 5 failed timeout cases*
*[INFO] Retry tasks added to queue: attention (retry 1/1, 5 cases, Card2 → Card3, reason: timeout)*

*[WARN] case attention_case_6 has failed 2 times consecutively, no further retries, marked as final failure*
*[INFO]: The retry task has been added to the queue. Attention! Retry for 2/2/4 cases. Exclude those cases that have failed multiple times, i.e., 1 cases. Process from Card3 to Card4.*

*[INFO] [Retry 1/2] Card 4: attention ✅ (4/4) (retry 2)*
```

## Key design considerations

### Types of failure that can be retried
- ✅ timeout: Timeout (hardware lockup, high load)
- ✅ oom_killed: OOM Kill (insufficient memory)
- ✅ subprocess_failure: Subprocess exception (hardware failure, environmental issues)
- ❌ Code error: Should not be retried

### Case Isolation Threshold
- **The 1th failure**: It may be an accidental issue. Retry is allowed.
- **The 2th failure**: It is likely a problem with the case itself. Stop retrying.
- Threshold = 2: Balancing the rate of false positives and efficiency

### Device Selection Strategy
1. Prioritize healthy cards that have not failed
2. If all cards fail, revert to the original device (may be an accidental issue)

### Device Mapping Strategy
1. Parse the parent process's`ASCEND_RT_VISIBLE_DEVICES`and other environment variables
2. Logical index mapped to physical device numbers
3. The sub-process uses the physical device number to ensure it runs on the correct card

## Advantages

1. **Increase success rate**: Hardware occasional issues will not cause the entire test case group to fail.
2. **Intelligent Isolation**: Automatically identify and exclude problematic cases
3. **Resource Optimization**: Avoid repeated freezing of the process in problematic cases.
4. **Batch Execution**: Maintain execution efficiency, not single-case execution
5. **Configurable**: Can adapt flexibly to different scenarios
6. **Backward Compatibility**: Enabled by default, can also be disabled
7. **Correct Mapping**: Fixed the device mapping issue in restricted visibility scenarios.

## Risk Control

1. **Limit number of retries**: Avoid infinite retries
2. **Timeout Calculation**: Recalculate the timeout period for retry tasks
3. **Log Recording**: Clearly record the retry history for easy diagnosis.
4. **Case Isolation**: Prevent wasted retry opportunities in bad cases
5. **Device Mapping**: Ensure that the sub-process runs on the correct physical card.

## Testing

- `tests/ut/test_retry_mechanism.py`: Retry mechanism testing (6 tests)
- `tests/ut/test_device_visibility.py`Device Visibility Mapping Test (6 tests)
  - Mapping when testing the visibility of parent processes is`6,7`Mapping of time
  - Test single-card mode`--device-id 6`mapping
  - Testing the conversion of logical indexes to physical devices

## Implementation files

- `src/kernel_eval/eval/process_pool.py`
  - `ProcessConfig`: Added a retry configuration field
  - `TaskUnit`: Added a retry tracking field
  - `_visible_device_tokens_from_env()`: Parse the physical device list
  - `_physical_device_token_for_task()`: Logical → Physical Mapping
  - `_should_narrow_child_visibility()`: Determine whether the visibility is narrowed
  - `_child_device_id()`: Computational sub-process logic device_id
  - `_build_env_for_task()`: Build sub-process environment variables (including physical device mapping)
  - `_select_device_for_retry()`: Device selection
  - `_process_retry_queue()`: Processing retry queue
  - `evaluate_task_units()`: Main scheduling logic
