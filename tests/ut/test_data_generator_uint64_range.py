#!/usr/bin/python3
# coding=utf-8

# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

import pytest
import torch

from kernel_eval.data.data_generator import DataGenerator


@pytest.mark.parametrize(
    "bounds",
    [
        [2**63 - 16, 2**63 - 1],
        [2**63, 2**63 + 15],
        [2**64 - 16, 2**64 - 1],
        [0, 2**64 - 1],
    ],
)
def test_uint64_ranges_at_and_above_int64_max_are_generated(bounds):
    generator = DataGenerator()

    def generate(seed):
        return generator.generate_input_tensors_from_case(
            [[128]], ["uint64"], [bounds], seed=seed
        )[0]

    actual = generate(17)
    values = actual.tolist()

    assert actual.dtype == torch.uint64
    assert actual.shape == (128,)
    assert all(bounds[0] <= value <= bounds[1] for value in values)
    assert torch.equal(actual, generate(17))
    assert values != generate(18).tolist()


def test_uint64_upper_half_range_supports_scalar_shape():
    actual = DataGenerator().generate_input_tensors_from_case(
        [[]], ["uint64"], [[2**64 - 8, 2**64 - 1]], seed=17
    )[0]

    assert actual.dtype == torch.uint64
    assert actual.shape == ()
    assert 2**64 - 8 <= actual.item() <= 2**64 - 1
