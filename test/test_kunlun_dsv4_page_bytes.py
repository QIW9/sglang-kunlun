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
"""Check the units used by the DSV4 KV pool and its host mirror."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch


@pytest.fixture
def hooks():
    root = Path(__file__).parents[1] / "sglang_kunlun/hooks/mem_cache"
    spec = importlib.util.spec_from_file_location(
        "cache.deepseek_v4_memory_pool", root / "deepseek_v4_memory_pool.py"
    )
    module = importlib.util.module_from_spec(spec)
    with patch.dict(
        sys.modules,
        {
            "sglang.srt.plugins.hook_registry": SimpleNamespace(
                HookType=SimpleNamespace(AROUND="around"),
                plugin_hook=lambda *a, **kw: lambda fn: fn,
            ),
            "cache._align": SimpleNamespace(
                alloc_2m_aligned=lambda shape, dtype, device: torch.zeros(
                    shape, dtype=dtype, device=device
                ),
                empty_cache=lambda: None,
            ),
        },
    ):
        spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("page_size", [1, 64, 128, 256])
def test_page_bytes_and_shape(hooks, dtype, page_size):
    pool = SimpleNamespace(page_size=page_size, store_dtype=dtype, device="cpu")
    fallback = Mock()
    buf = hooks.create_buffer_kunlun(fallback, pool, num_pages=3)
    assert buf.shape == (3, 512 * page_size)
    assert pool.kv_cache_total_dim == 512
    assert hooks.get_bytes_per_token_kunlun(fallback, pool) == 1024
    assert pool.bytes_per_page_padded == buf[0].nbytes == page_size * 1024
    fallback.assert_not_called()


def test_packed_cache_delegates_byte_accounting(hooks):
    pool = SimpleNamespace(store_dtype=torch.uint8)
    original = Mock(return_value=584)
    assert hooks.get_bytes_per_token_kunlun(original, pool) == 584
    original.assert_called_once_with(pool)
    create = Mock(return_value=torch.zeros((3, 576 * 130), dtype=torch.uint8))
    buf = hooks.create_buffer_kunlun(create, pool, num_pages=3)
    create.assert_called_once_with(pool, num_pages=3)
    assert buf.shape == create.return_value.shape
    assert buf.dtype == torch.uint8


@pytest.mark.skipif(
    importlib.util.find_spec("kunlun_ops") is None or not torch.cuda.is_available(),
    reason="requires the Kunlun runtime and a device",
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_host_page_holds_all_device_bytes(dtype):
    from sglang.srt.plugins import load_plugins

    load_plugins()
    from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4SingleKVPool
    from sglang.srt.mem_cache.memory_pool_host import DeepSeekV4PagedHostPool

    pool = DeepSeekV4SingleKVPool(256, 128, dtype, 448, 64, 2, "cuda", False)
    host = DeepSeekV4PagedHostPool(
        "swa",
        pool.kv_buffer,
        pool.bytes_per_page_padded,
        3,
        128,
        layout="page_first_direct",
        pin_memory=False,
    )
    for layer, buf in enumerate(pool.kv_buffer):
        assert buf.data_ptr() % (2 * 1024 * 1024) == 0
        assert buf[0].nbytes == host.item_bytes == 128 * pool.get_bytes_per_token()
        buf[1].copy_(torch.arange(buf.shape[1]).remainder(251).to(dtype) + layer)
        host.kv_buffer[1, layer, 0].copy_(buf[1].view(torch.uint8))
        assert torch.equal(host.kv_buffer[1, layer, 0].view(dtype), buf[1].cpu())
