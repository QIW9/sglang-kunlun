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
"""Multi-group MoE selection must not require a CUDA FlashInfer backend."""

import importlib.util

import pytest
import torch

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("kunlun_ops") is None or not torch.cuda.is_available(),
    reason="requires the Kunlun runtime and a device",
)


@pytest.mark.parametrize("normalize", [True, False])
@pytest.mark.parametrize("scale,apply", [(None, False), (1.5, True)])
@pytest.mark.parametrize("tokens", [0, 4])
def test_grouped_backend(tokens, scale, apply, normalize):
    from sglang.srt.plugins import load_plugins

    load_plugins()
    from sglang.srt.layers.moe.topk import TopKConfig, select_experts

    gen = torch.Generator().manual_seed(131)
    logits = torch.randn(tokens, 256, generator=gen)
    bias = torch.randn(256, generator=gen) * 0.25
    cfg = TopKConfig(
        top_k=8,
        use_grouped_topk=True,
        topk_group=4,
        num_expert_group=8,
        correction_bias=bias.cuda(),
        renormalize=normalize,
        scoring_func="sigmoid",
        routed_scaling_factor=scale,
        apply_routed_scaling_factor_on_output=apply,
    )
    x = logits.cuda()
    result = select_experts(x, x, cfg)
    w, idx = result.topk_weights.cpu(), result.topk_ids.cpu()
    assert w.dtype == torch.float32 and idx.dtype == torch.int32
    assert w.shape == idx.shape == (tokens, 8)
    if not tokens:
        return
    p = logits.sigmoid()
    ranked = (p + bias).view(tokens, 8, 32)
    groups = ranked.topk(2).values.sum(-1).topk(4).indices
    mask = torch.zeros(tokens, 8, dtype=torch.bool).scatter_(1, groups, True)
    ids = ranked.masked_fill(~mask[:, :, None], -torch.inf).flatten(1).topk(8).indices
    assert torch.equal(idx.long().sort().values, ids.sort().values)
    expected = p.gather(1, idx.long())
    if normalize:
        expected /= expected.sum(1, keepdim=True)
    if apply:
        expected *= scale
    torch.testing.assert_close(w, expected, rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize("groups,chosen,k", [(8, 4, 8), (1, 1, 1)])
@pytest.mark.parametrize("shared", [0, 1, 2])
@pytest.mark.parametrize("apply", [True, False])
def test_shared_and_single_routed_slot(groups, chosen, k, shared, apply):
    from sglang.srt.plugins import load_plugins

    load_plugins()
    from sglang.srt.layers.moe.topk import TopKConfig, select_experts

    gen = torch.Generator().manual_seed(229)
    x = torch.randn(4, 256, generator=gen).cuda()
    bias = torch.randn(256, generator=gen).cuda() * 0.25
    cfg = TopKConfig(
        top_k=k + shared,
        use_grouped_topk=True,
        topk_group=chosen,
        num_expert_group=groups,
        correction_bias=bias,
        renormalize=True,
        scoring_func="sigmoid",
        routed_scaling_factor=1.5,
        apply_routed_scaling_factor_on_output=apply,
        num_fused_shared_experts=shared,
    )
    result = select_experts(x, x, cfg)
    w, ids = result.topk_weights.cpu(), result.topk_ids.cpu()
    assert w.shape == ids.shape == (4, k + shared)
    probabilities = x.cpu().sigmoid()
    rank = (probabilities + bias.cpu()).view(4, groups, -1)
    winning = rank.topk(2).values.sum(-1).topk(chosen).indices
    mask = torch.zeros(4, groups, dtype=torch.bool).scatter_(1, winning, True)
    want = rank.masked_fill(~mask[:, :, None], -torch.inf).flatten(1).topk(k).indices
    assert torch.equal(ids[:, :k].long().sort().values, want.sort().values)
    scale = 1.5 if apply else 1.0
    torch.testing.assert_close(w[:, :k].sum(1), torch.full((4,), scale))
    if shared:
        assert ids[:, k:].tolist() == [list(range(256, 256 + shared))] * 4
        torch.testing.assert_close(w[:, k:], torch.full((4, shared), scale / 1.5))
