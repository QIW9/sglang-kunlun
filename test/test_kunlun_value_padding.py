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
"""Validate K/V head widths at the Kunlun cache write boundary."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch


@pytest.fixture
def writer(monkeypatch):
    path = Path(__file__).parents[1] / "sglang_kunlun/hooks/mem_cache/kunlun_pools.py"
    spec = importlib.util.spec_from_file_location("kunlun_pools", path)
    module = importlib.util.module_from_spec(spec)
    memory = SimpleNamespace(
        DSATokenToKVPool=object,
        MHATokenToKVPool=object,
        MLATokenToKVPool=object,
        unwrap_write_loc=lambda loc: (loc, None),
    )
    with patch.dict(
        sys.modules,
        {
            "sglang.srt.constants": SimpleNamespace(GPU_MEMORY_TYPE_KV_CACHE="kv"),
            "sglang.srt.layers.radix_attention": SimpleNamespace(RadixAttention=object),
            "sglang.srt.mem_cache.memory_pool": memory,
        },
    ):
        spec.loader.exec_module(module)
    op = Mock()
    monkeypatch.setitem(
        sys.modules, "kunlun_ops", SimpleNamespace(reshape_and_cache=op)
    )
    pool = module.KunlunMHATokenToKVPool()
    pool.start_layer = 0
    pool.head_num = 4
    pool.dtype = pool.store_dtype = torch.float16
    pool.k_buffer = pool.v_buffer = [None]
    return pool, op


@pytest.mark.parametrize(
    "k_width,v_width,declared",
    [
        (128, 96, 96),
        (128, 64, 64),
        (192, 128, 128),
        (128, 128, 96),
        (128, 96, 128),
        (128, 128, 128),
    ],
)
@pytest.mark.parametrize("head_first", [True, False])
def test_pad_to_physical_width(writer, k_width, v_width, declared, head_first):
    pool, op = writer
    pool.head_dim, pool.v_head_dim = k_width, declared
    k = torch.ones(3, 4, k_width, dtype=pool.dtype)
    v = torch.arange(3 * 4 * v_width).reshape(3, 4, v_width).half()
    pool.set_kv_buffer(
        SimpleNamespace(layer_id=0),
        torch.tensor([128, 254, 385]),
        k.transpose(0, 1) if head_first else k,
        v.transpose(0, 1) if head_first else v,
    )
    key, value = op.call_args.args[:2]
    assert key.is_contiguous() and value.is_contiguous()
    assert key.shape == value.shape == k.shape
    assert torch.equal(value[..., :v_width], v)
    assert not value[..., v_width:].any()


@pytest.mark.parametrize(
    "k_shape,v_shape",
    [
        ((3, 4, 128), (3, 4, 160)),
        ((3, 4, 96), (3, 4, 96)),
        ((3, 4, 128), (2, 4, 96)),
        ((3, 2, 128), (3, 2, 96)),
        ((3, 4, 128), (3, 96)),
    ],
)
def test_reject_invalid_shapes_before_kernel(writer, k_shape, v_shape):
    pool, op = writer
    pool.head_dim = 128
    pool.v_head_dim = 96
    with pytest.raises(ValueError, match="K/V"):
        pool.set_kv_buffer(
            SimpleNamespace(layer_id=0),
            torch.tensor([128, 254, 385]),
            torch.zeros(k_shape, dtype=pool.dtype),
            torch.zeros(v_shape, dtype=pool.dtype),
        )
    op.assert_not_called()


@pytest.mark.skipif(
    importlib.util.find_spec("kunlun_ops") is None or not torch.cuda.is_available(),
    reason="requires the Kunlun runtime and a device",
)
@pytest.mark.parametrize("head_dim,v_dim", [(128, 96), (128, 64), (192, 128)])
def test_padded_cache_on_device(head_dim, v_dim):
    from sglang.srt.plugins import load_plugins

    load_plugins()
    from sglang_kunlun.hooks.mem_cache.kunlun_pools import KunlunMHATokenToKVPool

    pool = KunlunMHATokenToKVPool(
        512,
        128,
        torch.float16,
        4,
        head_dim,
        1,
        "cuda",
        False,
        v_head_dim=v_dim,
        enable_alt_stream=False,
    )
    loc = torch.tensor([128, 255, 256, 398, 511, 607, 639], device="cuda")
    k = (
        torch.arange(len(loc) * 4 * head_dim)
        .reshape(-1, 4, head_dim)
        .remainder(997)
        .half()
        .cuda()
    )
    v = -k[..., :v_dim]
    pool.set_kv_buffer(SimpleNamespace(layer_id=0), loc, k, v)
    keys, values = pool.get_kv_buffer(0)
    assert torch.equal(keys[loc // 128, :, loc % 128], k)
    actual = values[loc // 128, :, loc % 128]
    assert torch.equal(actual[..., :v_dim], v)
    assert not actual[..., v_dim:].any()
