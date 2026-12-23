# Season 2 Public Benchmark Migration

The main `tasks/` directory uses the 60 Season 2 operators from PR 235, which was merged into the development repository. The source commit is `d5f55e7318cb72660187d6a5e4ca5ac92c022b58`. The original 53 tasks and their original metadata remain in `archives/season1/tasks/`.

## Public Scope

Each task provides `desc.md`, `proto.yaml`, `golden.py`, `cases.yaml`, and `cases.csv`. Public case IDs range from 1 to 20, for a total of 1200 cases. Hidden cases, internal selection reports, and internal tools are outside the scope of this synchronization.

| Level | Name | Operator Count |
|---|---|---:|
| L1 | Basic | 2 |
| L2 | Intermediate | 13 |
| L3 | Advanced | 27 |
| L4 | Complex | 13 |
| L5 | Challenge | 5 |

For the operator list and public file digests, see `tasks/suite_manifest.json`. Directories, prototypes, and schema entry points remain consistent. The public KV Cache API requires two output tensors to be returned explicitly. It allows aliases of the in-place updated input buffers and does not require an extra copy. It does not introduce an API extension that omits return values.

The manifest sets `files_sha256_policy` to `utf8_text_crlf_to_lf`. Before computing SHA256 for public UTF-8 text, it normalizes CRLF line endings to LF without stripping spaces, byte order marks, or final newlines. This avoids false digest mismatches across Windows and Linux checkouts while still detecting content changes. The Season 1 archive remains unchanged, and its historical regression tests read the archive explicitly. Historical proposals and the final suite manifest are validated separately.

Compared with the development suite, the public release aligns the schema, Golden implementation, and documentation entry points for index-gradient operators. It corrects differences in boolean value-domain types between YAML and CSV. MoE validation handles ties and NaN according to post-softmax top-k semantics. Expert indices for completed tokens must use the `num_expert` sentinel, and deterministic `row_idx` values are included in the standard accuracy comparison.

## Platforms and Performance Data

The public suite provides performance references for 910B2, 910C, 950PR, and 950DT. Evaluation selects the data for the actual platform.

910B2 and 910C each have 58 tasks and 1160 public records. On these platforms, `embedding_hash_table_lookup_or_insert` and `dynamic_mx_quant` are marked Unsupported / N/A. Exclude these two tasks from the pass-rate and score denominators based on the list in `suite_manifest.json`. 950PR and 950DT each have 60 tasks and 1200 public records.

Suite version 2.1.0 updates performance references for revised cases. Baseline estimation uses the runtime lower bound for the corresponding platform. `task_revision_cases` lists revised cases, and `imputed_baseline_cases` lists records filled under the rules for missing or degraded baselines. Verify estimated records on the target platform and software environment.

## Usage and Acceptance

The existing evaluation entry points read `tasks/` by default. To reproduce results for the original suite, specify `--task-dir archives/season1/tasks` explicitly. Season 1 and Season 2 use different tasks and cases. Label results separately and do not combine them in one ranking.

Before publishing, verify the file counts, public case IDs, YAML/CSV consistency, level consistency, Golden syntax and entry points, metadata references, and archive integrity. Run CPU regression tests for the new index validation contract. The static checks do not replace release acceptance checks: NPU compilation, full accuracy testing, and performance retesting.
