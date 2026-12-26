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
"""Regress extend capacity checks without dispatching an undersized page list."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch


@pytest.fixture
def allocator():
    path = (
        Path(__file__).parents[1] / "sglang_kunlun/hooks/mem_cache/kunlun_allocator.py"
    )
    spec = importlib.util.spec_from_file_location("allocator", path)
    module = importlib.util.module_from_spec(spec)
    utils = SimpleNamespace(
        get_bool_env_var=Mock(),
        next_power_of_2=Mock(),
        get_num_new_pages=Mock(return_value=2),
    )
    with patch.dict(
        sys.modules,
        {
            "sglang.srt.mem_cache.allocator": SimpleNamespace(
                PagedTokenToKVPoolAllocator=object
            ),
            "sglang.srt.utils": utils,
        },
    ):
        spec.loader.exec_module(module)
    pool = module.KunlunPagedTokenToKVPoolAllocator()
    pool.page_size = 128
    pool.device = "cpu"
    pool.need_sort = pool.debug_mode = False
    pool.free_pages = torch.tensor([3])
    pool.merge_and_sort_free = Mock()
    op = Mock(return_value=(torch.arange(384, 513), torch.tensor(2 << 32)))
    module._select_alloc_extend_func = lambda: op
    prefix = torch.tensor([0])
    seq = torch.tensor([129])
    args = (prefix, prefix, seq, seq, torch.tensor([-1]), 129)
    return pool, op, utils.get_num_new_pages, args


@pytest.mark.parametrize("precomputed", [None, 2])
def test_shortage_skips_kernel(allocator, precomputed):
    pool, op, count, args = allocator
    kwargs = {} if precomputed is None else {"num_new_pages": precomputed}
    assert pool.alloc_extend(*args, **kwargs) is None
    assert count.call_count == int(precomputed is None)
    op.assert_not_called()
    assert pool.free_pages.tolist() == [3]


@pytest.mark.parametrize("precomputed", [None, 2])
def test_reuse_released_page(allocator, precomputed):
    pool, op, count, args = allocator
    pool.need_sort = pool.debug_mode = True
    pool.merge_and_sort_free.side_effect = lambda: setattr(
        pool, "free_pages", torch.tensor([3, 4, 5])
    )
    kwargs = {} if precomputed is None else {"num_new_pages": precomputed}
    result = pool.alloc_extend(*args, **kwargs)
    assert torch.equal(result, torch.arange(384, 513))
    pool.merge_and_sort_free.assert_called_once()
    op.assert_called_once()
    assert count.call_count == int(precomputed is None)
    assert pool.free_pages.tolist() == [5]


def test_empty_extend_skips_kernel(allocator):
    pool, op, count, _ = allocator
    empty = torch.empty(0, dtype=torch.long)
    assert (
        pool.alloc_extend(empty, empty, empty, empty, empty, 0, num_new_pages=0).numel()
        == 0
    )
    op.assert_not_called()
    count.assert_not_called()


@pytest.mark.skipif(
    importlib.util.find_spec("kunlun_ops") is None or not torch.cuda.is_available(),
    reason="requires the Kunlun runtime and a device",
)
@pytest.mark.parametrize("fast", ["0", "1"])
def test_partial_page_and_exact_capacity_on_device(monkeypatch, fast):
    from sglang.srt.plugins import load_plugins

    load_plugins()
    from sglang_kunlun.hooks.mem_cache.kunlun_allocator import (
        KunlunPagedTokenToKVPoolAllocator,
    )

    monkeypatch.setenv("USE_FAST_ALLOC_EXTEND_KUNLUN", fast)
    pool = KunlunPagedTokenToKVPoolAllocator(
        384, 128, torch.float16, "cuda", None, True
    )
    pool.alloc(128)
    p = torch.tensor([126, 0])
    s = torch.tensor([130, 3])
    last = torch.tensor([253, -1], device="cuda", dtype=torch.int32)
    result = pool.alloc_extend(p.cuda(), p, s.cuda(), s, last, 7, num_new_pages=2)
    assert result.tolist() == [254, 255, 256, 257, 384, 385, 386]
    assert pool.available_size() == 0
