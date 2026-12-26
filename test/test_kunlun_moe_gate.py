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
"""Exercise the public sgl_kernel MoE gate with the installed Kunlun ABI."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


def gate():
    src = Path(__file__).parents[1] / "sglang_kunlun/kernels/sgl_kernel_kunlun/top_k.py"
    spec = importlib.util.spec_from_file_location("kunlun_gate", src)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.moe_fused_gate


@pytest.mark.parametrize("apply, expected", [(True, 1.5), (False, 1.0)])
def test_moe_gate_operator_contract(monkeypatch, apply, expected):
    x = torch.empty(2, 256)
    correction = torch.zeros(256, dtype=torch.float16)
    calls = []

    def run(
        x, topk_index, norm_score, block_statistic, bias, scale, n_group, topk_group
    ):
        calls.append(scale)
        assert (n_group, topk_group) == (8, 4)
        assert block_statistic.shape == (12, 256)
        assert block_statistic.dtype == torch.int32
        assert bias.dtype == torch.float32
        assert x.shape == (2, 256)
        topk_index.fill_(3)
        norm_score.fill_(scale / 8)

    op = SimpleNamespace(moe_sigmoid_group_topk_norm=run)
    monkeypatch.setitem(sys.modules, "kunlun_ops", op)
    weights, ids = gate()(x, correction, 8, 4, 8, 0, 1.5, apply)
    assert calls == [expected]
    assert weights.shape == ids.shape == (2, 8)
    assert weights.dtype == torch.float32 and ids.dtype == torch.int32
    assert (ids == 3).all() and (weights == expected / 8).all()


def test_empty_gate_does_not_launch(monkeypatch):
    monkeypatch.setitem(sys.modules, "kunlun_ops", SimpleNamespace())
    weights, ids = gate()(torch.empty(0, 256), torch.zeros(256), 8, 4, 8, 0, 1.0, True)
    assert weights.shape == ids.shape == (0, 8)
    assert weights.dtype == torch.float32 and ids.dtype == torch.int32


@pytest.mark.skipif(
    importlib.util.find_spec("kunlun_ops") is None or not torch.cuda.is_available(),
    reason="requires the Kunlun runtime and a device",
)
@pytest.mark.parametrize("apply", [True, False])
def test_moe_gate_matches_grouped_sigmoid(apply):
    from sglang.srt.plugins import load_plugins

    load_plugins()
    from sgl_kernel import moe_fused_gate

    gen = torch.Generator().manual_seed(131)
    logits = torch.randn(4, 256, generator=gen)
    bias = torch.randn(256, generator=gen) * 0.25
    scores = logits.sigmoid()
    ranked = (scores + bias).reshape(4, 8, 32)
    groups = ranked.topk(2).values.sum(-1).topk(4).indices
    mask = torch.zeros(4, 8, dtype=torch.bool).scatter_(1, groups, True)
    ids = ranked.masked_fill(~mask[:, :, None], -torch.inf).flatten(1).topk(8).indices
    expected = scores.gather(1, ids)
    expected = expected / expected.sum(1, keepdim=True) * (1.5 if apply else 1.0)
    weights, actual = moe_fused_gate(logits.cuda(), bias.cuda(), 8, 4, 8, 0, 1.5, apply)
    assert actual.dtype == torch.int32 and weights.dtype == torch.float32
    ref_ids, ref_order = ids.sort(-1)
    act_ids, act_order = actual.cpu().long().sort(-1)
    assert torch.equal(act_ids, ref_ids)
    torch.testing.assert_close(
        weights.cpu().gather(1, act_order),
        expected.gather(1, ref_order),
        rtol=1e-4,
        atol=1e-6,
    )
