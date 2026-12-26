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
"""Exercise the 384-expert sigmoid route used by Kimi K2."""

import importlib.util

import pytest
import torch

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("kunlun_ops") is None or not torch.cuda.is_available(),
    reason="requires the Kunlun runtime and a device",
)


@pytest.mark.parametrize("norm", [True, False])
@pytest.mark.parametrize("scale,apply", [(None, False), (1.5, False), (1.5, True)])
@pytest.mark.parametrize("k", [4, 8])
def test_kimi_fused_gate(norm, scale, apply, k):
    from sglang.srt.plugins import load_plugins

    load_plugins()
    from sglang.srt.layers.moe.topk import TopKConfig, select_experts

    gen = torch.Generator().manual_seed(53)
    logits = torch.randn(4, 384, generator=gen)
    bias = torch.randn(384, generator=gen) * 0.25
    x = logits.cuda()
    cfg = TopKConfig(
        top_k=k,
        use_grouped_topk=True,
        num_expert_group=1,
        topk_group=1,
        renormalize=norm,
        scoring_func="sigmoid",
        correction_bias=bias.cuda(),
        routed_scaling_factor=scale,
        apply_routed_scaling_factor_on_output=apply,
    )
    result = select_experts(x, x, cfg)
    scores = logits.sigmoid()
    ids = (scores + bias).topk(k).indices
    expected = scores.gather(1, ids)
    # Kimi's scaling factor is folded into renormalization.
    if norm:
        expected /= expected.sum(1, keepdim=True)
        if apply:
            expected *= scale
    assert result.topk_weights.dtype == torch.float32
    assert result.topk_ids.dtype == torch.int32
    assert torch.equal(result.topk_ids.cpu().long(), ids)
    torch.testing.assert_close(
        result.topk_weights.cpu(), expected, rtol=1e-4, atol=1e-6
    )


def test_empty_kimi_route():
    from sglang.srt.plugins import load_plugins

    load_plugins()
    from sgl_kernel import kimi_k2_moe_fused_gate

    weights, ids = kimi_k2_moe_fused_gate(
        torch.empty(0, 384, device="cuda"),
        torch.zeros(384, device="cuda"),
        8,
        True,
        None,
        False,
    )
    assert weights.shape == ids.shape == (0, 8)
    assert weights.dtype == torch.float32 and ids.dtype == torch.int32
