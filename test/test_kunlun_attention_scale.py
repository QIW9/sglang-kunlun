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
"""Test per-layer score scaling with a two-key analytical reference."""

import importlib.util
from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("kunlun_ops") is None or not torch.cuda.is_available(),
    reason="requires the Kunlun runtime and a device",
)


@pytest.mark.parametrize("mode", ["raw", "paged", "decode", "verify", "draft"])
@pytest.mark.parametrize("scale", [128**-0.5, 0.25])
def test_layer_scale(mode, scale):
    from sglang.srt.plugins import load_plugins

    load_plugins()
    from sglang.srt.layers.radix_attention import AttentionType
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    from sglang_kunlun.hooks.layers.attention.kunlun_backend import (
        KunlunAttentionBackend,
        KunlunAttentionMetadata,
    )

    heads, dim, page_size = 4, 128, 128
    kind = {
        "raw": ForwardMode.EXTEND,
        "paged": ForwardMode.EXTEND,
        "decode": ForwardMode.DECODE,
        "verify": ForwardMode.TARGET_VERIFY,
        "draft": ForwardMode.DRAFT_EXTEND_V2,
    }[mode]
    queries = 2 if mode in ("raw", "verify", "draft") else 1
    # At the final query QK^T is [0, 8], and only the second V is one.
    q = torch.zeros((queries, heads, dim), device="cuda", dtype=torch.float16)
    q[..., 0] = 2
    k = torch.zeros((2, heads, dim), device="cuda", dtype=q.dtype)
    v = torch.zeros_like(k)
    k[1, :, 0] = 4
    v[1].fill_(1)
    keys = torch.zeros((2, heads, page_size, dim), device="cuda", dtype=q.dtype)
    values = torch.zeros_like(keys)
    keys[1, :, :2] = k.transpose(0, 1)
    values[1, :, :2] = v.transpose(0, 1)
    q_lod = torch.tensor([0, queries], dtype=torch.int32)
    kv_lod = torch.tensor([0, 2], dtype=torch.int32)
    context = torch.tensor([2], dtype=torch.int32)
    meta = KunlunAttentionMetadata(
        cu_seqlens_q=q_lod.cuda(),
        cu_seqlens_k=kv_lod.cuda(),
        page_table=torch.tensor([[1]], device="cuda", dtype=torch.int32),
        max_seq_len_q=queries,
        max_seq_len_k=2,
        cache_seqlens_int32=context.cuda(),
        extra_attn_metadata=KunlunAttentionMetadata.KLXFlashAttentionExtraMetadata(
            cu_seqlens_q_cpu=q_lod,
            cu_seqlens_k_cpu=kv_lod,
            kv_lod_cpu=kv_lod,
            kv_lod_xpu=kv_lod.cuda(),
            context_len_tensor=context.cuda(),
            host_context_len_tensor=context,
        ),
    )
    backend = SimpleNamespace(
        forward_metadata=meta,
        use_mla=False,
        kv_cache_dtype_str="auto",
        fa_impl_ver=3,
        topk=1,
        page_size=page_size,
        speculative_num_draft_tokens=queries,
        has_local_attention=False,
        token_to_kv_pool=SimpleNamespace(get_kv_buffer=lambda _: (keys, values)),
    )
    layer = SimpleNamespace(
        layer_id=0,
        tp_q_head_num=heads,
        head_dim=dim,
        v_head_dim=dim,
        scaling=scale,
        sliding_window_size=-1,
        is_cross_attention=False,
        attn_type=AttentionType.DECODER,
    )
    batch = SimpleNamespace(batch_size=1, forward_mode=kind, spec_info=None)
    forward = (
        KunlunAttentionBackend.forward_decode
        if mode == "decode"
        else KunlunAttentionBackend.forward_extend
    )
    original = q.clone()
    result = forward(
        backend, q, k[-queries:], v[-queries:], layer, batch, save_kv_cache=False
    )
    expected = torch.zeros((queries, heads * dim), dtype=q.dtype)
    expected[-1].fill_(torch.tensor(8 * scale).sigmoid().item())
    torch.testing.assert_close(q, original)
    torch.testing.assert_close(result.cpu(), expected, rtol=0.002, atol=0.002)
