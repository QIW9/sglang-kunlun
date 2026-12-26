# Adapted from sgl-project/sglang (https://github.com/sgl-project/sglang)
# Copyright 2023-2024 SGLang Team
#
# This file has been modified by Baidu, Inc. to support Kunlun XPU.
# Modifications Copyright (c) 2026 Baidu, Inc. All rights reserved.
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
"""Kunlun paged KV pool allocator selected by platform factory.

Main-line ``SWATokenToKVPoolAllocator`` now uses
``current_platform.get_paged_allocator_cls()`` for OOT platforms, so allocator
customization can be expressed as a subclass instead of REPLACE hooks.
"""

from __future__ import annotations

import os

import torch
from sglang.srt.mem_cache.allocator import PagedTokenToKVPoolAllocator
from sglang.srt.utils import get_bool_env_var, get_num_new_pages, next_power_of_2


def _alloc_decode_torch_native(page_size, new_pages, seq_lens_cpu, last_loc):
    """Assign one page to each crossing row, in batch order."""
    # Use the same host lengths as get_num_new_pages. A device-side nonzero
    # or mask.sum().item() would synchronize the decode stream.
    rows = (seq_lens_cpu % page_size == 1).nonzero(as_tuple=True)[0]
    out = last_loc.to(torch.int64) + 1
    out.index_copy_(0, rows.to(out.device, non_blocking=True), new_pages * page_size)
    return out


def _alloc_extend_kunlun_xdnn(
    page_size,
    free_pages,
    prefix_lens,
    seq_lens,
    last_loc,
    extend_num_tokens,
):
    """xdnn fast path."""
    from torch_xmlir.nn.alloc_extend import Alloc_extend

    op = Alloc_extend()
    if last_loc.dtype != torch.int64:
        last_loc = last_loc.to(torch.int64)
    if prefix_lens.dtype != torch.int64:
        prefix_lens = prefix_lens.to(torch.int64)
    if seq_lens.dtype != torch.int64:
        seq_lens = seq_lens.to(torch.int64)
    out_indices, origin_num_new_pages = op(
        prefix_lens,
        seq_lens,
        last_loc,
        free_pages,
        page_size,
        extend_num_tokens,
    )
    out_indices = out_indices.to(torch.int32)
    return out_indices, origin_num_new_pages


def _alloc_extend_kunlun_kernel(
    page_size,
    free_pages,
    prefix_lens,
    seq_lens,
    last_loc,
    extend_num_tokens,
):
    """xspeedgate_ops kernel path."""
    bs = prefix_lens.shape[0]
    if prefix_lens.dtype != torch.int64:
        prefix_lens = prefix_lens.to(torch.int64)
    if seq_lens.dtype != torch.int64:
        seq_lens = seq_lens.to(torch.int64)
    if last_loc.dtype != torch.int64:
        last_loc = last_loc.to(torch.int64)
    out_indices = torch.zeros(extend_num_tokens, dtype=torch.int64, device="cuda")
    ret_value = torch.zeros(1, dtype=torch.int64, device="cuda")
    torch.ops.xspeedgate_ops.alloc_extend(
        prefix_lens,
        seq_lens,
        last_loc,
        free_pages,
        bs,
        page_size,
        extend_num_tokens,
        out_indices,
        ret_value,
    )
    return out_indices, ret_value


def _select_alloc_extend_func():
    if os.environ.get("USE_FAST_ALLOC_EXTEND_KUNLUN", "1") != "0":
        return _alloc_extend_kunlun_xdnn
    return _alloc_extend_kunlun_kernel


class KunlunPagedTokenToKVPoolAllocator(PagedTokenToKVPoolAllocator):
    """Kunlun allocator using xspeedgate_ops/xdnn-backed allocation kernels."""

    def alloc_extend(
        self,
        prefix_lens: torch.Tensor,
        prefix_lens_cpu: torch.Tensor,
        seq_lens: torch.Tensor,
        seq_lens_cpu: torch.Tensor,
        last_loc: torch.Tensor,
        extend_num_tokens: int,
        num_new_pages: int = None,
    ):
        """Allocate pages for extend tokens using the selected backend kernel."""
        if self.debug_mode:
            assert torch.all(
                (last_loc + 1) % self.page_size == prefix_lens % self.page_size
            )

        if extend_num_tokens == 0:
            return torch.empty((0,), dtype=torch.int64, device=self.device)

        # Both kernels need the entire allocation to fit before dispatch.
        # SWA callers may have already computed the count from these lengths.
        if num_new_pages is None:
            num_new_pages = get_num_new_pages(
                seq_lens=seq_lens_cpu,
                page_size=self.page_size,
                prefix_lens=prefix_lens_cpu,
            )
        if self.need_sort and num_new_pages > len(self.free_pages):
            self.merge_and_sort_free()
        if num_new_pages > len(self.free_pages):
            return None

        # XDNN rejects an empty tensor even when all new slots fit in
        # existing pages. Capacity was checked above, so this placeholder
        # cannot be allocated or enter the free list.
        pages = self.free_pages
        if pages.numel() == 0:
            pages = pages.new_zeros(1)

        alloc_fn = _select_alloc_extend_func()
        out_indices, origin_num_new_pages = alloc_fn(
            self.page_size,
            pages,
            prefix_lens,
            seq_lens,
            last_loc,
            extend_num_tokens,
        )

        if self.debug_mode:
            assert len(torch.unique(out_indices)) == len(out_indices)
            assert origin_num_new_pages.item() >> 32 == num_new_pages

        self.free_pages = self.free_pages[num_new_pages:]
        return out_indices

    def alloc_decode(
        self,
        seq_lens: torch.Tensor,
        seq_lens_cpu: torch.Tensor,
        last_loc: torch.Tensor,
    ):
        """Allocate decode slots, falling back to Torch for short page lists."""
        if self.debug_mode:
            assert torch.all(
                (last_loc + 2) % self.page_size == seq_lens % self.page_size
            )

        num_new_pages = get_num_new_pages(
            seq_lens=seq_lens_cpu,
            page_size=self.page_size,
            decode=True,
        )
        if num_new_pages == 0:
            return (last_loc + 1).to(torch.int64)

        bs = len(seq_lens)
        bs_upper = next_power_of_2(bs)
        if len(self.free_pages) < bs_upper:
            self.merge_and_sort_free()
        if len(self.free_pages) < num_new_pages:
            return None

        # The kernel reads free_pages up to bs_upper, including padding.
        # A shorter list can still satisfy every row crossing a page boundary.
        if len(self.free_pages) < bs_upper or get_bool_env_var(
            "USE_TORCH_ALLOC_DECODE_KUNLUN", "false"
        ):
            out_indices = _alloc_decode_torch_native(
                self.page_size,
                self.free_pages[:num_new_pages],
                seq_lens_cpu,
                last_loc,
            )
        else:
            out_indices = torch.empty((bs,), dtype=torch.int64, device=self.device)
            torch.ops.xspeedgate_ops.alloc_decode_kernel(
                seq_lens,
                last_loc.contiguous(),
                self.free_pages,
                out_indices,
                bs_upper,
                self.page_size,
                bs,
            )

        if self.debug_mode:
            assert len(torch.unique(out_indices)) == len(out_indices)

        self.free_pages = self.free_pages[num_new_pages:]
        return out_indices
