# CANN-Bench Version Policy

## 1. Independent Framework and Task Suite Versions

| File | Versioned Scope | Current Mainline |
|---|---|---|
| Root `VERSION` | `kernel_eval` and `auto_pipeline` framework | 1.0.0 |
| `tasks/metadata/VERSION` | Current official task suite | 2.1.0 (Season 2) |
| `<bench_root>/metadata/VERSION` | Any other task suite passed to the evaluation entry point | The version in this file |

For the scope, digests, and platform restrictions of the current official suite, see the [Season 2 migration notes](season2_migration_en.md) and [suite_manifest.json](../../tasks/suite_manifest.json). Season 1 resides in `archives/season1/tasks/` and uses its own metadata. Do not substitute the mainline suite version from the framework installation for the version of the bundle under evaluation.

## 2. Runtime Version Lookup and Scoring

[`_version.py`](../../src/kernel_eval/_version.py) provides the following:

```python
import kernel_eval
from kernel_eval._version import read_tasks_version

framework_version = kernel_eval.__version__  # Root VERSION.
bundled_tasks_version = kernel_eval.TASKS_VERSION  # tasks/metadata/VERSION in the installation directory.
actual_tasks_version = read_tasks_version("tasks")  # Explicitly select the root of the current task suite.
```

`read_tasks_version` reads only the first line of `<bench_root>/metadata/VERSION` and requires the `X.Y.Z` format. A missing file or invalid format raises an error. The reader ignores compatibility comments on subsequent lines. The `FRAMEWORK_VERSION` and `TASKS_VERSION` constants identify the framework and installed contents. Do not use them in place of the version of the bundle under evaluation.

The weight selection order is an explicit profile, then `CANN_BENCH_SCORE_WEIGHTS`, then the major version of the active task suite. See [score_weights.py](../../src/kernel_eval/base/score_weights.py) for the supported profiles:

| Profile | Compilation and Runtime | Accuracy | All-Pass Bonus | Performance |
|---|---:|---:|---:|---:|
| 1 | 0.20 | 0.30 | 0 | 0.50 |
| 2 | 0.05 | 0.20 | 0.05 | 0.70 |

The evaluator does not silently fall back if no valid version or explicit override is available, or if the selected profile is unknown. When recomputing scores for historical or custom data without a VERSION file, explicitly select a supported profile and report the version as unknown. The independent `CANN_BENCH_PERF_METRIC` setting selects the `eq3` or `eq3_log` formula. Do not infer the formula from the weight profile. Archive `tasks_version`, `score_weight_profile`, and `perf_metric` from the report together.

## 3. Version Changes and Releases

The framework and task suite follow semantic versioning and undergo separate approval and release. Use MAJOR for incompatible contract changes, MINOR for backward-compatible features or task additions, and PATCH for fixes. Assess the impact on the release before selecting a version bump. Do not infer it from the number of changed files.

When updating the task suite, keep the public scope, case IDs, YAML/CSV files, digests, and platform-specific metadata in sync. Update the tests for the fixed suite to match the approved scope. Changing the version file affects what the runtime reads. It **does not refresh the manifest, data, or tests automatically**.

Run the release checks in this order:

1. Confirm the framework or task suite version and compatibility scope for the release.
2. Update the root `VERSION` or the active suite's `metadata/VERSION`. Synchronize `suite_manifest.json` and the corresponding metadata.
3. Update the [changelog](../changelog_en.md). Distinguish framework changes from task suite changes.
4. Run the relevant checks from the repository root:

   ```bash
   PYTHONPATH=src python -m pytest tests/ut/test_version_consistency.py \
     tests/ut/test_season2_public_suite.py
   ```

5. Validate software compatibility, compilation, accuracy, and performance on the target hardware before release. CPU checks do not replace NPU validation.
6. After the PR merges, release maintainers tag the approved commit as `vX.Y.Z` for the framework or `tasks-vX.Y.Z` for the suite. These layers change independently, so releases do not always need both tags.

## 4. Compatibility Declarations and Other Directories

Sample task suite version file:

```text
2.1.0
# requires-framework: >=1.0.0
```

`requires-framework` is currently a compatibility declaration. `read_tasks_version` does not parse or enforce this condition. Publishers and users must still verify that the versions are compatible. Do not claim that the framework checks compatibility automatically.

`bench_lab/` and `examples/` do not ship with official `tasks/` releases. Suites from these directories must still follow the version and weight selection rules when passed to the scoring entry point. For example, `examples/tasks/metadata/VERSION` is 1.0.0. An experimental suite without an official release version must not silently use the mainline scoring profile.

The Docker tag currently combines the framework VERSION, SoC, CPU architecture, and ops mode. It does not identify the task suite version separately. To reproduce a score, record the image digest, build commit, task suite version, hardware, and scoring settings. See [docker/eval](../../docker/eval/README_en.md).
