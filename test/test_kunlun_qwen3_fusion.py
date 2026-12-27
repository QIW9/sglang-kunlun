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
"""Validate the opt-in Qwen3 split, QK normalization and RoPE hook."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, patch

import pytest
import torch


@pytest.fixture
def hook():
    path = Path(__file__).parents[1] / "sglang_kunlun/hooks/models/qwen3.py"
    spec = importlib.util.spec_from_file_location("qwen3_fusion", path)
    module = importlib.util.module_from_spec(spec)
    registry = NS(HookType=NS(AROUND="around"), plugin_hook=lambda **kw: lambda f: f)
    with patch.dict(
        sys.modules,
        {
            "sglang.srt.plugins.hook_registry": registry,
            "sglang.srt.layers.rotary_embedding.base": NS(RotaryEmbedding=NS),
        },
    ):
        spec.loader.exec_module(module)
    return module


def test_table_packing_and_invalidation(hook):
    source = torch.arange(3 * 128).view(3, 128).half()
    rope = NS(cos_sin_cache=source)
    table = hook._packed_table(rope)
    assert table.shape == (2, 1, 3, 128)
    assert table.dtype == torch.float32 and table.is_contiguous()
    for i, half in enumerate(source.float().chunk(2, dim=-1)):
        torch.testing.assert_close(table[i, 0], torch.cat([half, half], dim=1))
    assert hook._packed_table(rope) is table
    source.add_(1)
    updated = hook._packed_table(rope)
    assert updated is not table
    torch.testing.assert_close(updated, table + 1)
    rope.cos_sin_cache = torch.cat([source, source])
    assert hook._packed_table(rope).shape == (2, 1, 6, 128)
    with torch.inference_mode():
        rope.cos_sin_cache = source.clone()
    assert hook._packed_table(rope) is None


def test_unsupported_rope_skips_fusion(hook):
    native = MagicMock(return_value="native")
    module = NS(rotary_emb=NS(is_neox_style=False))
    assert hook._prepare_qkv(native, module, None, None) == "native"
    native.assert_called_once_with(module, None, None)


@pytest.mark.parametrize(
    "status", [1, TypeError("operator mismatch"), RuntimeError("not supported")]
)
def test_operator_failure_disables_fusion(hook, monkeypatch, status):
    native = MagicMock(return_value="native")
    monkeypatch.setattr(hook, "_supported", lambda *args: True)
    op = MagicMock(return_value=status)
    if isinstance(status, Exception):
        op.side_effect = status
    layer = NS(
        rotary_emb=NS(cos_sin_cache=torch.ones(4, 128)),
        num_heads=8,
        num_kv_heads=4,
        head_dim=128,
        q_norm=NS(weight=torch.ones(128), variance_epsilon=1e-6),
        k_norm=NS(weight=torch.ones(128)),
        qkv_proj=MagicMock(return_value=(torch.zeros(1, 16 * 128), None)),
    )
    with patch.dict(sys.modules, {"kunlun_ops": NS(split_norm_rope_neox2=op)}):
        for _ in range(2):
            assert (
                hook._prepare_qkv(
                    native, layer, torch.tensor([2]), torch.zeros(1, 1024)
                )
                == "native"
            )
    assert native.call_count == 2 and op.call_count == 1
    assert layer.qkv_proj.call_count == 1


@pytest.mark.skipif(
    importlib.util.find_spec("kunlun_ops") is None or not torch.cuda.is_available(),
    reason="requires the Kunlun runtime and a device",
)
@pytest.mark.parametrize("heads,hidden", [(8, 1024), (16, 2560)])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("n", [1, 129])
def test_fused_output_on_device(heads, hidden, dtype, n):
    from sglang.srt.plugins import load_plugins

    load_plugins()
    from sglang.srt.layers.rotary_embedding.base import RotaryEmbedding

    from sglang_kunlun.hooks.models.qwen3 import _prepare_qkv

    gen = torch.Generator().manual_seed(181)
    with patch(
        "sglang.srt.server_args._global_server_args",
        NS(rl_on_policy_target=None),
    ):
        rope = RotaryEmbedding(128, 128, 4096, 1000000, True, torch.float16).cuda()
    qkv = torch.randn(n, (heads + 8) * 128, generator=gen).half()
    q_weight = (1 + torch.randn(128, generator=gen) * 0.1).half()
    k_weight = (1 + torch.randn(128, generator=gen) * 0.1).half()
    positions = torch.randint(0, 4096, (n,), dtype=dtype, generator=gen)
    layer = NS(
        rotary_emb=rope,
        num_heads=heads,
        num_kv_heads=4,
        head_dim=128,
        total_num_heads=heads * 2,
        total_num_kv_heads=8,
        q_norm=NS(weight=q_weight.cuda(), variance_epsilon=1e-6),
        k_norm=NS(weight=k_weight.cuda(), variance_epsilon=1e-6),
        qkv_proj=MagicMock(return_value=(qkv.cuda(), None), quant_config=None),
        q_size=heads * 128,
        kv_size=4 * 128,
    )
    hidden_states = torch.zeros((n, hidden), dtype=torch.float16, device="cuda")
    native = MagicMock(side_effect=AssertionError("unexpected fallback"))
    q, k, v = _prepare_qkv(native, layer, positions.cuda(), hidden_states)
    raw = qkv.view(n, heads + 8, 128)
    cos, sin = rope.cos_sin_cache.cpu().float()[positions.long()].chunk(2, dim=-1)
    for result, x, weight in [
        (q, raw[:, :heads], q_weight),
        (k, raw[:, heads : heads + 4], k_weight),
    ]:
        normalized = torch.nn.functional.rms_norm(
            x.float(), (128,), weight.float(), eps=1e-6
        )
        a, b = normalized.chunk(2, dim=-1)
        expected = torch.cat(
            (a * cos[:, None] - b * sin[:, None], b * cos[:, None] + a * sin[:, None]),
            -1,
        )
        torch.testing.assert_close(
            result.cpu().float().view_as(expected), expected, atol=0.006, rtol=0.003
        )
    torch.testing.assert_close(v.cpu().view(n, 4, 128), raw[:, -4:], atol=0, rtol=0)
