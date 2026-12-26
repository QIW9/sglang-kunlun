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
"""Check prefix metadata and actual attention for all ordinary prefill modes."""

import importlib.util
from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("kunlun_ops") is None or not torch.cuda.is_available(),
    reason="requires the Kunlun runtime and a device",
)


@pytest.mark.parametrize("mode", ["EXTEND", "MIXED", "SPLIT_PREFILL"])
@pytest.mark.parametrize("prefix", [0, 128])
def test_mixed_prefill(monkeypatch, mode, prefix):
    from sglang.srt.plugins import load_plugins

    load_plugins()
    from sglang.srt.layers.radix_attention import AttentionType
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    from sglang_kunlun.hooks.layers.attention.kunlun_backend import (
        KunlunAttentionBackend,
    )

    # The first request prefills three tokens. The second appends just
    # one token to its own cache and may need a second page.
    heads, dim, page_size = 4, 128, 128
    device = "cuda"
    seq_lens = torch.tensor([3, prefix + 1], dtype=torch.int64)
    batch = SimpleNamespace(
        batch_size=2,
        forward_mode=ForwardMode[mode],
        req_pool_indices=torch.tensor([0, 1], device=device, dtype=torch.int64),
        seq_lens_cpu=seq_lens,
        seq_lens=seq_lens.cuda(),
        extend_seq_lens=torch.tensor([3, 1], device=device, dtype=torch.int32),
        extend_seq_lens_cpu=[3, 1],
        extend_prefix_lens_cpu=[0, prefix],
        encoder_lens=None,
    )
    slots = torch.arange(2 * page_size, device=device, dtype=torch.int32)
    table = torch.stack((slots + page_size, slots + 2 * page_size))
    key = torch.zeros((4, heads, page_size, dim), device=device, dtype=torch.float16)
    value = torch.zeros_like(key)
    backend = SimpleNamespace(
        use_mla=False,
        use_sliding_window_kv_pool=False,
        kv_cache_dtype_str="auto",
        fa_impl_ver=3,
        has_local_attention=False,
        page_size=page_size,
        device=device,
        topk=1,
        req_to_token_pool=SimpleNamespace(req_to_token=table),
        token_to_kv_pool=SimpleNamespace(get_kv_buffer=lambda _: (key, value)),
        _maybe_init_local_attn_metadata=lambda *args: None,
    )

    def reject_readback(tensor, *args, **kwargs):
        raise AssertionError("host lengths are already available")

    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "cpu", reject_readback)
        KunlunAttentionBackend.init_forward_metadata(backend, batch)
    meta = backend.forward_metadata
    extra = meta.extra_attn_metadata
    assert extra.kv_lod_cpu is extra.cu_seqlens_k_cpu
    assert extra.kv_lod_xpu is meta.cu_seqlens_k
    assert extra.kv_lod_cpu.device.type == extra.cu_seqlens_q_cpu.device.type == "cpu"
    if not prefix:
        assert extra.cu_seqlens_q_cpu is extra.kv_lod_cpu
    for lod in (meta.cu_seqlens_q, extra.cu_seqlens_q_cpu):
        assert lod is not None
        assert lod.dtype == torch.int32 and lod.tolist() == [0, 3, 4]
    for lod in (
        meta.cu_seqlens_k,
        extra.cu_seqlens_k_cpu,
        extra.kv_lod_cpu,
        extra.kv_lod_xpu,
    ):
        assert lod is not None
        assert lod.dtype == torch.int32 and lod.tolist() == [0, 3, 4 + prefix]

    layer = SimpleNamespace(
        layer_id=0,
        tp_q_head_num=heads,
        head_dim=dim,
        v_head_dim=dim,
        sliding_window_size=-1,
        is_cross_attention=False,
        attn_type=AttentionType.DECODER,
    )
    q = torch.zeros((4, heads, dim), device=device, dtype=key.dtype)
    k, v = torch.zeros_like(q), torch.zeros_like(q)
    # Uniform attention over all visible tokens gives the last query 1.
    # Ignoring the prefix would instead give it prefix + 1.
    v[-1].fill_(prefix + 1)
    value[2 + prefix // page_size, :, 0] = v[-1]
    result = KunlunAttentionBackend.forward_extend(
        backend, q, k, v, layer, batch, save_kv_cache=False
    )
    expected = torch.zeros((4, heads * dim), dtype=q.dtype)
    expected[-1].fill_(1)
    torch.testing.assert_close(result.cpu(), expected, rtol=2e-3, atol=2e-3)
