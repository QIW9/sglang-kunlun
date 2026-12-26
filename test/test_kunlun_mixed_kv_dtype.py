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
"""Cover Kunlun cache writes, raw/paged prefill and decode in both directions."""

import importlib.util
from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("kunlun_ops") is None or not torch.cuda.is_available(),
    reason="requires the Kunlun runtime and a device",
)


@pytest.mark.parametrize(
    "model_dtype,kv_dtype",
    [
        (torch.float16, torch.bfloat16),
        (torch.bfloat16, torch.float16),
        (torch.float16, torch.float16),
        (torch.bfloat16, torch.bfloat16),
    ],
)
@pytest.mark.parametrize("mode", ["write", "raw", "paged", "decode"])
def test_attention_dtypes(model_dtype, kv_dtype, mode):
    from sglang.srt.plugins import load_plugins

    load_plugins()
    from sglang.srt.layers.radix_attention import AttentionType
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    from sglang_kunlun.hooks.layers.attention.kunlun_backend import (
        KunlunAttentionBackend,
        KunlunAttentionMetadata,
    )
    from sglang_kunlun.hooks.mem_cache.kunlun_pools import KunlunMHATokenToKVPool

    heads, dim = 4, 128
    pool = KunlunMHATokenToKVPool(
        256, 128, kv_dtype, heads, dim, 1, "cuda", False, enable_alt_stream=False
    )
    layer = SimpleNamespace(
        layer_id=0,
        tp_q_head_num=heads,
        tp_k_head_num=heads,
        head_dim=dim,
        v_head_dim=dim,
        k_scale=None,
        v_scale=None,
        sliding_window_size=-1,
        is_cross_attention=False,
        attn_type=AttentionType.DECODER,
    )
    n = 1 if mode == "decode" else 4
    total = n + (128 if mode in ("paged", "decode") else 0)
    q = torch.zeros(n, heads, dim, device="cuda", dtype=model_dtype)
    k = torch.ones_like(q)
    v = torch.full_like(q, 2)
    slots = torch.arange(128 + total - n, 128 + total, device="cuda")
    if mode == "write":
        # Non-quantized storage must not rescale or mutate activations.
        pool.set_kv_buffer(layer, slots, k, v, k_scale=2.0, v_scale=4.0)
        assert torch.all(k == 1) and torch.all(v == 2)
        key, value = pool.get_kv_buffer(0)
        assert key.dtype == value.dtype == kv_dtype
        assert torch.equal(key[1, :, :n], k.transpose(0, 1).to(kv_dtype))
        assert torch.equal(value[1, :, :n], v.transpose(0, 1).to(kv_dtype))
        return

    # Constant values make every valid attention row exactly two, including
    # paged rows that attend to the previous block.
    key, value = pool.get_kv_buffer(0)
    key[1:].fill_(1)
    value[1:].fill_(2)
    q_lod = torch.tensor([0, n], dtype=torch.int32)
    kv_lod = torch.tensor([0, total], dtype=torch.int32)
    metadata = KunlunAttentionMetadata(
        cu_seqlens_q=q_lod.cuda(),
        cu_seqlens_k=kv_lod.cuda(),
        page_table=torch.tensor([[1, 2]], dtype=torch.int32, device="cuda"),
        max_seq_len_q=n,
        cache_seqlens_int32=kv_lod[1:].cuda(),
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
        kv_cache_dtype_str="bf16" if kv_dtype == torch.bfloat16 else "float16",
        kv_cache_dtype=kv_dtype,
        fa_impl_ver=3,
        has_local_attention=False,
        page_size=128,
        token_to_kv_pool=pool,
    )
    batch = SimpleNamespace(
        batch_size=1,
        forward_mode=ForwardMode.DECODE if mode == "decode" else ForwardMode.EXTEND,
        out_cache_loc=slots,
        spec_info=None,
    )
    forward = (
        KunlunAttentionBackend.forward_decode
        if mode == "decode"
        else KunlunAttentionBackend.forward_extend
    )
    output = forward(backend, q, k, v, layer, batch, save_kv_cache=False)
    assert output.dtype == model_dtype
    torch.testing.assert_close(
        output.cpu(),
        torch.full((n, heads * dim), 2, dtype=model_dtype),
        atol=0.02,
        rtol=0,
    )


def test_reject_unsupported_storage_without_mutating_inputs():
    from sglang.srt.plugins import load_plugins

    load_plugins()
    from sglang_kunlun.hooks.mem_cache.kunlun_pools import KunlunMHATokenToKVPool

    pool = SimpleNamespace(dtype=torch.uint8, head_dim=128, v_head_dim=128)
    k = torch.ones(2, 4, 128, dtype=torch.float16)
    v = torch.full_like(k, 2)
    with pytest.raises(ValueError, match="Unsupported Kunlun MHA cache conversion"):
        KunlunMHATokenToKVPool.set_kv_buffer(
            pool,
            SimpleNamespace(layer_id=0),
            torch.tensor([128, 129]),
            k,
            v,
            k_scale=2.0,
            v_scale=4.0,
        )
    assert torch.all(k == 1) and torch.all(v == 2)
