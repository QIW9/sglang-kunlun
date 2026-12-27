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
"""Verify out-of-tree MLA pool construction for SGLang 0.5.14."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch


@pytest.fixture
def mla_pool():
    class BaseMLA:
        def __init__(self, size, *, kv_lora_rank):
            self.size = size
            self.rank = kv_lora_rank

    path = Path(__file__).parents[1] / "sglang_kunlun/hooks/mem_cache/kunlun_pools.py"
    spec = importlib.util.spec_from_file_location("kunlun_pools", path)
    module = importlib.util.module_from_spec(spec)
    pools = SimpleNamespace(
        MLATokenToKVPool=BaseMLA,
        DSATokenToKVPool=object,
        MHATokenToKVPool=object,
        unwrap_write_loc=lambda loc: (loc, None),
    )
    with patch.dict(
        sys.modules,
        {
            "sglang.srt.constants": SimpleNamespace(GPU_MEMORY_TYPE_KV_CACHE="kv"),
            "sglang.srt.layers.radix_attention": SimpleNamespace(RadixAttention=object),
            "sglang.srt.mem_cache.memory_pool": pools,
        },
    ):
        spec.loader.exec_module(module)
    return module.KunlunMLATokenToKVPool


@pytest.mark.parametrize("kwargs", [{}, {"index_head_dim": None}])
def test_mla_pool_init(mla_pool, kwargs):
    pool = mla_pool(256, kv_lora_rank=512, **kwargs)
    assert (pool.size, pool.rank) == (256, 512)


def test_reject_indexed_or_unknown_arguments(mla_pool):
    with pytest.raises(TypeError, match="index_head_dim"):
        mla_pool(256, kv_lora_rank=512, index_head_dim=128)
    with pytest.raises(TypeError, match="wrong_kw"):
        mla_pool(256, kv_lora_rank=512, wrong_kw=True)


@pytest.mark.skipif(
    importlib.util.find_spec("kunlun_ops") is None or not torch.cuda.is_available(),
    reason="needs a Kunlun device and kunlun_ops",
)
def test_platform_mla_pool():
    from sglang.srt.plugins import load_plugins

    load_plugins()
    from sglang.srt.platforms import current_platform

    cls = current_platform.get_mla_kv_pool_cls()
    pool = cls(
        256,
        page_size=128,
        dtype=torch.bfloat16,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        index_head_dim=None,
        layer_num=2,
        device="cuda",
        enable_memory_saver=False,
        start_layer=1,
        end_layer=3,
    )
    for layer in (1, 2):
        assert pool.get_key_buffer(layer).shape == (384, 1, 576)
        assert pool.get_value_buffer(layer).shape == (384, 1, 512)
