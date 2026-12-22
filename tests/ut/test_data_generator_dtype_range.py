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


@pytest.mark.parametrize("input_dist", ["uniform", "normal"])
@pytest.mark.parametrize(
    "dtype,high",
    [
        ("float16", 1.0005),
        ("bfloat16", 1.004),
        ("float32", 1.0000001),
    ],
)
def test_cast_keeps_generated_values_inside_value_range(dtype, high, input_dist):
    low = 1.0
    values = DataGenerator(input_dist=input_dist).generate_input_tensors_from_case(
        [[100000]], [dtype], [[low, high]], seed=17
    )[0]

    assert values.dtype == getattr(torch, dtype)
    assert values.shape == (100000,)
    assert all(low <= value <= high for value in values.tolist())


@pytest.mark.parametrize("input_dist", ["uniform", "normal"])
def test_float16_range_with_representable_upper_endpoint_uses_it(input_dist):
    low, high = 1.0, 1.0009765625
    values = DataGenerator(input_dist=input_dist).generate_input_tensors_from_case(
        [[100000]], ["float16"], [[low, high]], seed=17
    )[0]

    assert all(low <= value <= high for value in values.tolist())
    assert max(values.tolist()) == high


def test_float32_control_stays_inside_same_value_range():
    low, high = 1.0, 1.0005
    values = DataGenerator().generate_input_tensors_from_case(
        [[100000]], ["float32"], [[low, high]], seed=17
    )[0]

    assert all(low <= value <= high for value in values.tolist())


@pytest.mark.parametrize("input_dist", ["uniform", "normal"])
def test_float16_range_without_representable_value_fails_explicitly(input_dist):
    with pytest.raises(ValueError, match="no values representable as torch.float16"):
        DataGenerator(input_dist=input_dist).generate_input_tensors_from_case(
            [[8]], ["float16"], [[1.0004, 1.0005]], seed=17
        )
