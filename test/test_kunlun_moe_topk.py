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
"""Test the unbiased output weights and expert IDs of non-grouped routers."""

import importlib.util
from pathlib import Path

import pytest
import torch


def ops():
    src = Path(__file__).parents[1] / "sglang_kunlun/kernels/sgl_kernel_kunlun/top_k.py"
    spec = importlib.util.spec_from_file_location("kunlun_topk", src)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def reference(logits, k, scoring, norm, bias=None, cap=0.0):
    x = logits.float()
    if cap > 0:
        x = (x / cap).tanh() * cap
    p = x.sigmoid() if scoring == "sigmoid" else x.softmax(-1)
    rank = p if bias is None else p + bias
    ids = rank.topk(k).indices
    w = p.gather(1, ids)
    if norm:
        w = w / w.sum(1, keepdim=True).clamp_min(1e-20)
    return w, ids


@pytest.mark.parametrize("norm", [False, True])
@pytest.mark.parametrize("scoring", ["sigmoid", "softmax"])
def test_in_place_bias_and_soft_cap(scoring, norm):
    gate = ops()
    logits = torch.tensor([[4.0, 0.0, -1.0, -2.0], [1.0, 2.0, -4.0, -3.0]])
    bias = torch.tensor([-3.0, 1.0, 2.0, 3.0])
    w = torch.empty(2, 2)
    ids = torch.empty_like(w, dtype=torch.int32)
    cap = 1.5 if scoring == "softmax" else 0.0
    if scoring == "softmax":
        returned = gate.topk_softmax(w, ids, logits, norm, cap, bias)
    else:
        returned = gate.topk_sigmoid(w, ids, logits, norm, bias)
    expected, selected = reference(logits, 2, scoring, norm, bias, cap)
    assert returned is None
    assert torch.equal(ids.long(), selected)
    torch.testing.assert_close(w, expected)


def test_empty_and_zero_probabilities():
    gate = ops()
    logits = torch.full((2, 4), -1000.0)
    w = torch.empty(2, 2)
    ids = torch.empty_like(w, dtype=torch.int32)
    gate.topk_sigmoid(w, ids, logits, True)
    assert w.eq(0).all()
    for fn in (gate.topk_softmax, gate.topk_sigmoid):
        fn(w[:0], ids[:0], logits[:0], True)


@pytest.mark.skipif(
    importlib.util.find_spec("kunlun_ops") is None or not torch.cuda.is_available(),
    reason="requires the Kunlun runtime and a device",
)
@pytest.mark.parametrize(
    "scoring,biased", [("softmax", False), ("sigmoid", False), ("sigmoid", True)]
)
@pytest.mark.parametrize("norm", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_non_grouped_router(scoring, biased, norm, dtype):
    from sglang.srt.plugins import load_plugins

    load_plugins()
    from sglang.srt.layers.moe.topk import TopKConfig, select_experts

    gen = torch.Generator().manual_seed(53)
    logits = torch.randn(4, 128, generator=gen).to(dtype)
    bias = torch.randn(128, generator=gen) * 0.25 if biased else None
    expected, ids = reference(logits, 8, scoring, norm, bias)
    x = logits.cuda()
    cfg = TopKConfig(
        top_k=8,
        renormalize=norm,
        scoring_func=scoring,
        correction_bias=bias.cuda() if biased else None,
    )
    result = select_experts(x, x, cfg)
    weights, selected = result.topk_weights.cpu(), result.topk_ids.cpu()
    assert selected.dtype == torch.int32 and weights.dtype == torch.float32
    order = selected.long().sort(-1)
    expected_order = ids.sort(-1)
    assert torch.equal(order.values, expected_order.values)
    torch.testing.assert_close(
        weights.gather(1, order.indices),
        expected.gather(1, expected_order.indices),
        rtol=2e-4,
        atol=2e-6,
    )
