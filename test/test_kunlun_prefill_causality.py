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
"""Exercise raw and paged prefill using the real Kunlun operator."""

import importlib.util
from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("kunlun_ops") is None or not torch.cuda.is_available(),
    reason="requires the Kunlun runtime and a device",
)


@pytest.mark.parametrize("prefix", [0, 128])
@pytest.mark.parametrize("kind", ["decoder", "shared", "encoder", "cross"])
def test_prefill_mask(prefix, kind):
    from sglang.srt.plugins import load_plugins

    load_plugins()
    from sglang.srt.layers.radix_attention import AttentionType
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    from sglang_kunlun.hooks.layers.attention.kunlun_backend import (
        KunlunAttentionBackend,
        KunlunAttentionMetadata,
    )

    # Zero logits give a uniform distribution over visible tokens. Only
    # the last value is nonzero, so even one future token changes the answer.
    n, heads, dim = 4, 4, 128
    total = prefix + n
    q = torch.zeros((n, heads, dim), device="cuda", dtype=torch.float16)
    k, v = torch.zeros_like(q), torch.zeros_like(q)
    v[-1].fill_(total)
    key = torch.zeros((3, heads, 128, dim), device="cuda", dtype=q.dtype)
    value = torch.zeros_like(key)
    value[1 + prefix // 128, :, :n] = v.transpose(0, 1)
    table = torch.tensor([[1, 2]], device="cuda", dtype=torch.int32)
    q_lod = torch.tensor([0, n], dtype=torch.int32)
    kv_lod = torch.tensor([0, total], dtype=torch.int32)
    metadata = KunlunAttentionMetadata(
        cu_seqlens_q=q_lod.cuda(),
        cu_seqlens_k=kv_lod.cuda(),
        page_table=table,
        encoder_page_table=table,
        encoder_cu_seqlens_k=kv_lod.cuda(),
        max_seq_len_q=n,
        extra_attn_metadata=KunlunAttentionMetadata.KLXFlashAttentionExtraMetadata(
            cu_seqlens_q_cpu=q_lod,
            cu_seqlens_k_cpu=kv_lod,
            kv_lod_cpu=kv_lod,
            kv_lod_xpu=kv_lod.cuda(),
        ),
    )
    backend = SimpleNamespace(
        forward_metadata=metadata,
        use_mla=False,
        kv_cache_dtype_str="auto",
        fa_impl_ver=3,
        has_local_attention=False,
        token_to_kv_pool=SimpleNamespace(get_kv_buffer=lambda _: (key, value)),
    )
    layer = SimpleNamespace(
        layer_id=0,
        tp_q_head_num=heads,
        head_dim=dim,
        v_head_dim=dim,
        sliding_window_size=-1,
        is_cross_attention=kind == "cross",
        attn_type=(
            AttentionType.ENCODER_ONLY if kind == "encoder" else AttentionType.DECODER
        ),
    )
    batch = SimpleNamespace(batch_size=1, forward_mode=ForwardMode.EXTEND)
    if kind == "shared":
        # A previous layer has populated the cache, including this chunk.
        k = v = None
    out = KunlunAttentionBackend.forward_extend(
        backend,
        q,
        k,
        v,
        layer,
        batch,
        save_kv_cache=False,
    )
    expected = torch.ones((n, heads * dim), dtype=q.dtype)
    if kind in ("decoder", "shared"):
        expected[:-1].zero_()
    torch.testing.assert_close(out.cpu(), expected, rtol=2e-3, atol=2e-3)
