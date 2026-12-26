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
"""CPU regression tests for decode allocation at the end of the page pool."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch


@pytest.fixture
def allocator_module():
    # CI installs SGLang without its runtime dependencies. Import the actual
    # allocator against just the CPU helpers it calls, without loading SRT.
    path = (
        Path(__file__).parents[1] / "sglang_kunlun/hooks/mem_cache/kunlun_allocator.py"
    )
    spec = importlib.util.spec_from_file_location("kunlun_allocator", path)
    module = importlib.util.module_from_spec(spec)
    utils = SimpleNamespace(
        get_num_new_pages=lambda seq_lens, page_size, decode: int(
            (seq_lens % page_size == 1).sum()
        ),
        next_power_of_2=lambda n: 1 << (n - 1).bit_length(),
        get_bool_env_var=lambda *args: False,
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
    return module


def make_allocator(module, free):
    pool = module.KunlunPagedTokenToKVPoolAllocator()
    pool.device = "cpu"
    pool.page_size = 128
    pool.debug_mode = True
    pool.need_sort = False
    pool.free_pages = torch.arange(22, 22 + free)
    pool.merge_and_sort_free = Mock()
    return pool


@pytest.mark.parametrize("free", [6, 9, 15])
def test_tail_allocates_only_crossing_rows(allocator_module, free):
    pool = make_allocator(allocator_module, free)
    seq = torch.tensor([258, 257, 257] * 3)
    last = torch.tensor(
        [128, 383, 511, 512, 767, 895, 896, 1151, 1279], dtype=torch.int32
    )
    result = pool.alloc_decode(seq, seq, last)
    assert result is not None
    assert result.dtype == torch.int64
    assert result.tolist() == [129, 2816, 2944, 513, 3072, 3200, 897, 3328, 3456]
    assert pool.free_pages.tolist() == list(range(28, 22 + free))


def test_no_new_page_and_real_exhaustion(allocator_module):
    pool = make_allocator(allocator_module, 0)
    seq = torch.tensor([258, 259])
    last = torch.tensor([128, 257], dtype=torch.int32)
    result = pool.alloc_decode(seq, seq, last)
    assert result.dtype == torch.int64
    assert result.tolist() == [129, 258]
    pool.free_pages = torch.tensor([22])
    seq = torch.tensor([257, 257])
    assert pool.alloc_decode(seq, seq, torch.tensor([255, 383])) is None
    assert pool.free_pages.tolist() == [22]


@pytest.mark.parametrize("force_torch", [True, False])
def test_merged_pages_allow_fast_path(allocator_module, monkeypatch, force_torch):
    pool = make_allocator(allocator_module, 1)
    pool.need_sort = True
    pool.merge_and_sort_free.side_effect = lambda: setattr(
        pool, "free_pages", torch.arange(22, 26)
    )
    monkeypatch.setattr(allocator_module, "get_bool_env_var", lambda *args: force_torch)
    seq = torch.tensor([257, 258, 257])
    last = torch.tensor([255, 256, 511], dtype=torch.int32)

    def kernel(seq_lens, last_loc, pages, output, upper, size, bs):
        assert (len(pages), upper, size, bs) == (4, 4, 128, 3)
        output.copy_(torch.tensor([2816, 257, 2944]))

    op = Mock(side_effect=kernel)
    monkeypatch.setattr(
        torch.ops.xspeedgate_ops, "alloc_decode_kernel", op, raising=False
    )
    assert pool.alloc_decode(seq, seq, last).tolist() == [2816, 257, 2944]
    assert op.call_count == int(not force_torch)
    assert pool.free_pages.tolist() == [24, 25]
