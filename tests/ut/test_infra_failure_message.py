#!/usr/bin/python3
# coding=utf-8

# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""
UT: 精度阶段失败的提交者可见信息前缀（issue #200）

结构性失败（如主机侧 fp64 临时张量分配的 RuntimeError）已被
base/result.py 的 STRUCTURAL_FAILURE_MARKERS 归类为 compile/runtime
error，但 evaluator 曾统一冠以"精度不达标"前缀，并附带
MERE=0.000000 这类不可能为真的数值。这里固定展示侧与分类侧一致：
结构性失败用"执行失败"前缀，真正的数值分歧维持"精度不达标"。
"""

import sys
from pathlib import Path

import pytest

# 路径设置（与 tests/ut 下其它用例一致）
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from kernel_eval.base.result import AccuracyResult, OutputResult
from kernel_eval.eval.evaluator import _format_accuracy_failure_error_msg


class _StubOutput(OutputResult):
    def __init__(self, passed, error_msg=""):
        self.index = 0
        self.passed = passed
        self.dtype = "float32"
        self.error_msg = error_msg

    def to_dict(self):
        return {"index": self.index, "passed": self.passed,
                "dtype": self.dtype, "error_msg": self.error_msg}

    @classmethod
    def from_dict(cls, data):
        return cls(data.get("passed", False), data.get("error_msg", ""))

    def format_summary(self):
        status = "✅" if self.passed else "❌"
        return f"[{self.dtype}] {status} {self.error_msg}".strip()


_RUNTIME_ERROR = "RuntimeError: CPU fp64 allocation failed (out of memory)"


class TestStructuralFailurePrefix:
    def test_runtime_error_output_uses_execution_prefix(self):
        # 多输出格式分支：output_results 中带结构性失败标记
        ar = AccuracyResult(
            passed=False,
            output_results=[_StubOutput(False, _RUNTIME_ERROR)],
        )
        msg = _format_accuracy_failure_error_msg(ar)
        assert msg.startswith("执行失败"), msg
        assert "精度不达标" not in msg
        assert _RUNTIME_ERROR in msg

    def test_runtime_error_legacy_format_uses_execution_prefix(self):
        # 旧格式分支：error_msg 中带结构性失败标记，无 output_results
        ar = AccuracyResult(passed=False, error_msg=_RUNTIME_ERROR)
        msg = _format_accuracy_failure_error_msg(ar)
        assert msg.startswith("执行失败"), msg
        assert "精度不达标" not in msg

    def test_allocation_error_does_not_surface_fake_zeros(self):
        # issue #200 的核心抱怨：MERE=0.000000 这类假数值不得再出现
        ar = AccuracyResult(passed=False, error_msg=_RUNTIME_ERROR)
        msg = _format_accuracy_failure_error_msg(ar)
        assert "MERE(0.000000e+00)" not in msg


class TestPrecisionMismatchPrefixUnchanged:
    def test_true_mismatch_keeps_precision_prefix(self):
        # 真正的数值分歧：无任何结构性标记，维持历史前缀（控制组）
        ar = AccuracyResult(
            passed=False,
            threshold=1e-3,
            metadata={"mere": 2e-3, "mare": 5e-2},
        )
        msg = _format_accuracy_failure_error_msg(ar)
        assert msg.startswith("精度不达标"), msg
        assert "MERE(2.000000e-03)" in msg

    def test_empty_failure_keeps_precision_prefix(self):
        ar = AccuracyResult(passed=False)
        msg = _format_accuracy_failure_error_msg(ar)
        assert msg == "精度不达标", msg
