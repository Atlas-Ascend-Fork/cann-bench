# Pre-commit Configuration Guide

## Quick Start Guide

```bash
# 1: Install pre-commit
pip3 install pre-commit

# 2: Install Git Hooks (future git commits will automatically trigger checks)
cd /path/to/cann-bench
pre-commit install        # Cancel: Uninstall pre-commit

# 3: Configure git pc alias (run checks for commits within a specified range, execute once per environment)
git config --global alias.pc '!f() { pre-commit run --files $(git diff --name-only "$@"); }; f'
git pc HEAD~x        # Check the last x commits
```

After completing the above configuration,`git commit` the checks will automatically execute without manual intervention. See the full instructions below.

## I. Overview

Pre-commit is a Git Hooks framework that automatically runs code checks and formatting at `git commit` time, intercepting compliance issues in advance to prevent remote CI gating failures.

| Hook | Functionality |
|------|------|
| **pre-commit-hooks** | Line endings, file endings, YAML/JSON legality, merge conflict markers, private key detection |
| **clang-format** | C/C++/asc code formatting, following `.clang-format` |
| **ruff-check / ruff-format** | Python static checking (automatic fixes) + formatting |
| **codespell** | Spelling check (terms like CANN/ascend are exempted from checking) |
| **OAT Check** | Open-source compliance checks (license headers, binary/archives interception) |

## II. Environment Requirements

- **Git**: 2.0+,**Python**: 3.9+,**pre-commit**: 4.0+

> clang-format / ruff / codespell are automatically downloaded by pre-commit during the first run (see `.pre-commit-config.yaml`for versions); OAT is automatically `pip install oat-py`during the first run as well. No manual installation is required.

## III. Installation and Configuration

```bash
# 1: Install pre-commit
pip3 install pre-commit

# 2: Install Git Hooks
cd /path/to/cann-bench
pre-commit install        # Cancel: Uninstall pre-commit

# 3: Configure git pc alias (run checks for commits within a specified range, execute once per environment)
git config --global alias.pc '!f() { pre-commit run --files $(git diff --name-only "$@"); }; f'
git pc HEAD~x        # Check the last x commits
```

## IV. Daily Use

```bash
# Automatic checks during commits
git add . && git commit -m "msg"

# Manual execution
pre-commit run                        # Commit area
pre-commit run clang-format           # Single hook

# Check the specified file
pre-commit run --files src/foo.py tests/bar.cpp

# Check the specified directory (pre-commit does not support directory parameters; use find to generate a list of files)
find ops -type f | xargs pre-commit run --files

# Skip (in emergency cases)
git commit --no-verify -m "msg"
```

## V. Failure troubleshooting

Search for items in the output `Failed` Locate the failure item, review the output processing below the hook, or send it to AI for repair suggestions.

Reports of hook interceptions should be saved (not included in git); can be reviewed at any time:

- `codespell_reports/codespell.log`: Spelling match list
- `oat_reports/result.txt`: OAT (Remote Hook) Report

| Errors                  | Reason               | Handling method                                          |
|-----------------------|--------------------|---------------------------------------------------|
| clang-format Failed   | Code has compliance issues | Re-run pre-commit after rebasing the latest code; repeat again `git add` Commit again afterwards |
| OAT Compliance Failed | Missing copyright statements, etc.       | Search `OAT Scan Result Summary` Locate the file; copyright statements cannot be automatically corrected; manual supplementation is required based on the file headers in the repository |

## VI. Review historical commits (skip with --no-verify)

Run additional checks on commit files within the specified range:

```bash
git pc HEAD~x        # Last x commits
git pc <commit>^     # A specific commit
```

> Some hooks will automatically repair files; after repair, re-commit is necessary `git add` And add additional commits

## VII. Explanation of check items

1. **pre-commit-hooks** (v4. 6.0): trailing-whitespace (the MD file retains a hard line break syntax with double spaces at the end of lines), end-of-file-fixer, check-yaml/json`tsconfig*` and `.claude/settings.json` Exemptions such as JSONC exemptions, check-merge-conflict, and detect-private-key (2 masking test firmware exemptions); check-added-large-files has been removed (legal large files such as documentation images are not subject to restrictions)
2. **clang-format** (v18, 1.8): Follow project guidelines `.clang-format`(Google-style formatting: 4 uses spaces for indentation, 120 uses column limits; enumerations are line-by-line, constructor initialization lists are line-wrapped, function definitions have line breaks, pointers are left-aligned) `int* ptr`);`third_party/`,`kb/`(Snapshot extracted)`.html/.csv/.svg` Exclude
3. **ruff** (v0.14.14): ruff-check (`--fix` + `--unsafe-fixes`Enable all rules that can be automatically repaired; exemptions are limited to rules that cannot be automatically repaired) + ruff-format
4. **codespell** (v2. 4.1): Spelling check,**Only check markdown** (`files: \.md$`); CANN, ascend,`AscendC::Te`Terms such as nd format are already added to the whitelist;`kb/` Do not check for extracted snapshots
5. **OAT**Remote compliance hook (HiAgent/compliance, rev v1, 0.6; business warehouse does not maintain scripts). Based on oat-py, it checks the license header (YAML, CSV, PNG/mjs are exempted; sh scripts without a header need to be supplemented upon contact, refer to the file header in the warehouse). Prohibits binary and archive files. Note:`tools/opsbot` Built-in `[tool.ruff]` Sub-projects are checked according to their file-level configurations

## VIII. Common Issues

**Q1: Why is the check for OAT very slow on the first submission?**

First run requires `pip install oat-py`This is a normal phenomenon, and it will be resolved soon.

**Q2: Manually format C/C++ completely?**

```bash
bash scripts/format_cpp.sh            # The entire repository
bash scripts/format_cpp.sh ops        # Specified directory
```

Automatically exclude `build/`,`build_out/`,`third_party/`,`.git/`.

**Q3: How to make it effective globally, so that newly cloned repositories automatically inherit it?**

```bash
mkdir -p ~/.git-templates
pre-commit init-templatedir ~/.git-templates
git config --global init.templatedir ~/.git-templates

# Existing repositories need to recopy the template
cd /path/to/cann-bench && git init
```

> Hook is just a launcher, actual checks still read from the current repository; `.pre-commit-config.yaml`If the repository where this file is located is not configured, it will be automatically skipped, and there is no impact on each other.

Cancel:`git config --global --unset init.templatedir && rm -rf ~/.git-templates`

**Q4: When is it necessary to install local clang-format?**

Only when manually formatting in batches (`bash scripts/format_cpp.sh`When needed, it is recommended to use 18.x; for daily use. `git commit` triggered pre-commit does not rely on this tool.

```bash
sudo apt install clang-format
```

## Related documents

- [Official pre-commit documentation](https://pre-commit.com/)
- [clang-format configuration](https://clang.llvm.org/docs/ClangFormatStyleOptions.html)
- [OAT tool](https://gitcode.com/openharmony-sig/tools_oat)
