# Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Verify both weight modes of the grouped sigmoid router on Kunlun."""

import importlib.util

import pytest
import torch

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("kunlun_ops") is None or not torch.cuda.is_available(),
    reason="requires the Kunlun runtime and a device",
)


@pytest.mark.parametrize("normalize", [False, True])
@pytest.mark.parametrize(
    "experts, k, scale", [(64, 2, 1.0), (128, 4, 1.5), (256, 8, 0.75)]
)
def test_grouped_topk_weights(experts, k, scale, normalize):
    from sglang.srt.plugins import load_plugins

    load_plugins()
    from sglang.jit_kernel.grouped_topk import grouped_topk
    from sglang.srt.layers.moe.topk import biased_grouped_topk_gpu

    gen = torch.Generator().manual_seed(131)
    logits = torch.randn(4, experts, generator=gen)
    bias = torch.randn(experts, generator=gen) * 0.25
    scores = logits.sigmoid()
    ids = (scores + bias).topk(k).indices
    expected = scores.gather(1, ids)
    if normalize:
        expected /= expected.sum(1, keepdim=True)
    expected *= scale
    x, b = logits.cuda(), bias.cuda()
    for weights, actual in (
        grouped_topk(x, b, 1, 1, k, normalize, scale),
        biased_grouped_topk_gpu(x, x, b, k, normalize, 1, 1, 0, scale, True),
    ):
        assert weights.dtype == torch.float32 and actual.dtype == torch.int32
        assert torch.equal(actual.cpu().long(), ids)
        torch.testing.assert_close(weights.cpu(), expected, rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize("normalize", [False, True])
def test_ties_use_unbiased_weights(normalize):
    from sglang.srt.plugins import load_plugins

    load_plugins()
    from sglang.jit_kernel.grouped_topk import grouped_topk

    logits = torch.zeros(2, 128, device="cuda")
    bias = torch.full((128,), -2.0, device="cuda")
    bias[1] = -0.2
    weights, actual = grouped_topk(logits, bias, 1, 1, 4, normalize, 1.5)
    assert actual.tolist() == [[1, 0, 2, 3]] * 2
    expected = torch.full((2, 4), 0.375 if normalize else 0.75)
    torch.testing.assert_close(weights.cpu(), expected)
    weights, actual = grouped_topk(logits[:0], bias, 1, 1, 4, normalize, 1.5)
    assert weights.shape == actual.shape == (0, 4)
