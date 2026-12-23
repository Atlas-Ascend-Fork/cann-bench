# Season 1 Benchmark Archive

This directory preserves the complete set of 53 tasks from `tasks/` before the switch to Season 2. It includes the original task files, performance metadata, and version files. The archive comes from upstream commit `524885b`; only the paths changed, not the file contents.

The default suite now has 60 tasks and resides in the repository root's `tasks/` directory. The default task scan excludes this archive. Do not compare historical scores directly with scores from the new suite.

To reproduce results for the original suite, run `scripts/run_evaluation.sh --task-dir archives/season1/tasks` from the repository root and provide the candidate package arguments required by the script. Accurate reproduction also requires the historical evaluation engine version and matching hardware.
