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
"""Kunlun-specific KV pool subclasses.

These subclasses override methods that would otherwise need REPLACE hooks,
allowing the platform factory methods to return them directly so the main
sglang code never needs patching for these classes.
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import Optional

import torch
import torch.nn.functional as F
from sglang.srt.constants import GPU_MEMORY_TYPE_KV_CACHE
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.mem_cache.memory_pool import (
    DSATokenToKVPool,
    MHATokenToKVPool,
    MLATokenToKVPool,
    unwrap_write_loc,
)


class KunlunMHATokenToKVPool(MHATokenToKVPool):
    """Kunlun MHA KV pool with custom buffer creation and reshape-and-cache support."""

    def _create_buffers(self):
        """Create Kunlun-compatible key and value cache buffers."""
        with self.memory_saver_adapter.region(GPU_MEMORY_TYPE_KV_CACHE):
            with (
                torch.cuda.use_mem_pool(self.custom_mem_pool)
                if self.enable_custom_mem_pool
                else nullcontext()
            ):
                # reshape_and_cache and paged attention both expect
                # [block, head, offset, dim]. Block 0 holds padding slots.
                num_blocks = (self.size + self.page_size - 1) // self.page_size + 1
                shape = (num_blocks, self.head_num, self.page_size, self.head_dim)
                self.k_buffer = [
                    torch.zeros(shape, dtype=self.store_dtype, device=self.device)
                    for _ in range(self.layer_num)
                ]
                self.v_buffer = [
                    torch.zeros(shape, dtype=self.store_dtype, device=self.device)
                    for _ in range(self.layer_num)
                ]
        buffers = self.k_buffer + self.v_buffer
        self.data_ptrs = torch.tensor(
            [buf.data_ptr() for buf in buffers], dtype=torch.uint64, device=self.device
        )
        self.k_data_ptrs = self.data_ptrs[: self.layer_num]
        self.v_data_ptrs = self.data_ptrs[self.layer_num :]
        self.data_strides = torch.tensor(
            [buf[0].nbytes for buf in buffers], dtype=torch.int64, device=self.device
        )

    def set_kv_buffer(
        self,
        layer: RadixAttention,
        loc_info,  # KVWriteLoc
        cache_k: torch.Tensor,
        cache_v: torch.Tensor,
        k_scale: Optional[float] = None,
        v_scale: Optional[float] = None,
        layer_id_override: Optional[int] = None,
    ):
        """Set KV cache buffer using the kunlun_ops reshape_and_cache kernel."""
        from kunlun_ops import reshape_and_cache

        loc, _ = unwrap_write_loc(loc_info)

        # The kernel reads one full physical head per K and V. The input may
        # already be padded, even when the layer has a narrower value head.
        if (
            cache_k.ndim != 3
            or cache_v.ndim != 3
            or cache_k.shape[:2] != cache_v.shape[:2]
            or cache_k.shape[-1] != self.head_dim
            or not 0 < cache_v.shape[-1] <= self.head_dim
        ):
            raise ValueError(
                f"Invalid K/V shapes {tuple(cache_k.shape)}, {tuple(cache_v.shape)} "
                f"for cache head width {self.head_dim}"
            )
        padding = self.head_dim - cache_v.shape[-1]
        if padding:
            cache_v = F.pad(cache_v, (0, padding))
        if layer_id_override is not None:
            layer_id = layer_id_override
        else:
            layer_id = layer.layer_id
        if cache_k.dtype != self.dtype or cache_v.dtype != self.dtype:
            # FP16/BF16 cache writes need a plain conversion. Quantization
            # scales apply only to the separate quantized storage path.
            if self.dtype in (torch.float16, torch.bfloat16):
                cache_k = cache_k.to(self.dtype)
                cache_v = cache_v.to(self.dtype)
            elif getattr(self, "enable_int8_kv_cache", False):
                if k_scale is not None:
                    cache_k = cache_k / k_scale
                if v_scale is not None:
                    cache_v = cache_v / v_scale
            else:
                raise ValueError(
                    f"Unsupported Kunlun MHA cache conversion from "
                    f"{cache_k.dtype}/{cache_v.dtype} to {self.dtype}"
                )

        if self.store_dtype != self.dtype:
            cache_k = cache_k.view(self.store_dtype)
            cache_v = cache_v.view(self.store_dtype)

        if cache_k.shape[:2] == (loc.numel(), self.head_num):
            k_bhd = cache_k.contiguous()
            v_bhd = cache_v.contiguous()
        elif cache_k.shape[:2] == (self.head_num, loc.numel()):
            k_bhd = cache_k.permute(1, 0, 2).contiguous()
            v_bhd = cache_v.permute(1, 0, 2).contiguous()
        else:
            raise ValueError(
                f"Unexpected K/V shape {tuple(cache_k.shape)} for "
                f"{loc.numel()} slots and {self.head_num} heads"
            )

        k4 = self.k_buffer[layer_id - self.start_layer]
        v4 = self.v_buffer[layer_id - self.start_layer]
        reshape_and_cache(k_bhd, v_bhd, k4, v4, loc.to(torch.int32), None, None, 0)

    def set_kv_buffer_prefix_valid(
        self,
        layer: RadixAttention,
        loc_2d: torch.Tensor,
        commit_lens: torch.Tensor,
        cache_k: torch.Tensor,
        cache_v: torch.Tensor,
        k_scale: Optional[float] = None,
        v_scale: Optional[float] = None,
        layer_id_override: Optional[int] = None,
    ):
        """Write only the accepted prefix of each dense draft block."""
        if loc_2d.ndim != 2:
            raise ValueError("loc_2d must be a batch of slot rows")
        if commit_lens.shape != (loc_2d.shape[0],):
            raise ValueError("commit_lens must match the loc_2d batch size")
        if cache_k.shape[0] != loc_2d.numel() or cache_v.shape[0] != loc_2d.numel():
            raise ValueError("Dense KV rows must match the number of slots")
        if not loc_2d.numel():
            return

        # The upstream Triton path assumes token-major buffers. Compact the
        # accepted rows before invoking the regular Kunlun paged writer.
        slots = loc_2d.to(self.device, non_blocking=True)
        lengths = commit_lens.to(self.device, non_blocking=True)
        offsets = torch.arange(slots.shape[1], device=slots.device)
        valid = offsets[None, :] < lengths[:, None]
        rows = valid.flatten().nonzero(as_tuple=True)[0]
        if not rows.numel():
            return
        self.set_kv_buffer(
            layer,
            slots.flatten().index_select(0, rows),
            cache_k.index_select(0, rows),
            cache_v.index_select(0, rows),
            k_scale,
            v_scale,
            layer_id_override=layer_id_override,
        )

    def get_contiguous_buf_infos(self):
        """PD transfers whole pages, including every head and page offset."""
        buffers = self.k_buffer + self.v_buffer
        return (
            [buf.data_ptr() for buf in buffers],
            [buf.nbytes for buf in buffers],
            [buf[0].nbytes for buf in buffers],
        )

    def _slot_indices(self, slots):
        # Flattening [block, head, offset, dim] would mix heads and tokens.
        slots = torch.as_tensor(slots, device=self.device, dtype=torch.long).reshape(-1)
        return slots // self.page_size, slice(None), slots % self.page_size

    def _init_kv_copy_and_warmup(self):
        # The upstream Triton kernel assumes contiguous token rows.
        # Paged Kunlun copies below need no kernel configuration.
        self._kv_copy_config = None

    def move_kv_cache(self, tgt_loc: torch.Tensor, src_loc: torch.Tensor):
        """Move token slots, including overlapping source and target pages."""
        if self.layer_num == 0:
            return
        if tgt_loc.numel() != src_loc.numel():
            raise ValueError("Source and target slot counts must match")
        if tgt_loc.numel() == 0:
            return

        from sglang.srt.utils.async_probe import maybe_detect_oob

        limit = self.size + self.page_size
        maybe_detect_oob(tgt_loc, 0, limit, "move_kv_cache tgt_loc")
        maybe_detect_oob(src_loc, 0, limit, "move_kv_cache src_loc")
        target = self._slot_indices(tgt_loc)
        source = self._slot_indices(src_loc)
        for buf in self.k_buffer + self.v_buffer:
            # Advanced indexing materializes all source rows before scatter.
            buf[target] = buf[source]

    def get_cpu_copy(self, indices, mamba_indices=None):
        """Gather token rows in the allocator's layer-major, chunked format."""
        torch.cuda.synchronize()
        kv_cache_cpu = [[] for _ in range(self.layer_num)]
        chunk_size = self.cpu_offloading_chunk_size
        for start in range(0, len(indices), chunk_size):
            index = self._slot_indices(indices[start : start + chunk_size])
            for layer, (k, v) in enumerate(zip(self.k_buffer, self.v_buffer)):
                kv_cache_cpu[layer].append(
                    [
                        k[index].to("cpu", non_blocking=True),
                        v[index].to("cpu", non_blocking=True),
                    ]
                )
        torch.cuda.synchronize()
        return kv_cache_cpu

    def load_cpu_copy(self, kv_cache_cpu, indices, mamba_indices=None):
        """Scatter token rows into their physical pages, preserving other slots."""
        torch.cuda.synchronize()
        chunk_size = self.cpu_offloading_chunk_size
        for start in range(0, len(indices), chunk_size):
            index = self._slot_indices(indices[start : start + chunk_size])
            for layer, (k, v) in enumerate(zip(self.k_buffer, self.v_buffer)):
                k_cpu, v_cpu = kv_cache_cpu[layer][start // chunk_size]
                assert k_cpu.shape[0] == v_cpu.shape[0] == index[0].numel()
                k[index] = k_cpu.to(k.device, non_blocking=True)
                v[index] = v_cpu.to(v.device, non_blocking=True)
        torch.cuda.synchronize()


class KunlunMLATokenToKVPool(MLATokenToKVPool):
    """Kunlun MLA KV pool with custom KV buffer set/get operations."""

    def set_mla_kv_buffer(self, layer, loc, cache_k_nope, cache_k_rope):
        """Set MLA KV buffer using the kunlun_ops triton kernel."""
        from kunlun_ops import set_mla_kv_buffer_triton

        layer_id = layer.layer_id
        if cache_k_nope.dtype != self.dtype:
            cache_k_nope = cache_k_nope.to(self.dtype)
            cache_k_rope = cache_k_rope.to(self.dtype)
        if self.store_dtype != self.dtype:
            cache_k_nope = cache_k_nope.view(self.store_dtype)
            cache_k_rope = cache_k_rope.view(self.store_dtype)

        set_mla_kv_buffer_triton(
            self.kv_buffer[layer_id],
            loc,
            cache_k_nope.contiguous().view(
                cache_k_nope.shape[0], cache_k_nope.shape[-1]
            ),
            cache_k_rope.contiguous().view(
                cache_k_rope.shape[0], cache_k_rope.shape[-1]
            ),
        )

    def get_mla_kv_buffer(
        self,
        layer: RadixAttention,
        loc: torch.Tensor,
        dst_dtype: Optional[torch.dtype] = None,
    ):
        """Get MLA KV buffer using the xspeedgate_ops kernel."""
        layer_id = layer.layer_id
        kv_buffer = self.get_key_buffer(layer_id)
        dst_dtype = dst_dtype or self.dtype
        cache_k_nope = torch.empty(
            (loc.shape[0], 1, self.kv_lora_rank),
            dtype=dst_dtype,
            device=kv_buffer.device,
        )
        cache_k_rope = torch.empty(
            (loc.shape[0], 1, self.qk_rope_head_dim),
            dtype=dst_dtype,
            device=kv_buffer.device,
        )
        torch.ops.xspeedgate_ops.get_mla_kv_buffer(
            kv_buffer,
            loc,
            cache_k_nope,
            cache_k_rope,
        )
        return cache_k_nope, cache_k_rope


class KunlunNSATokenToKVPool(DSATokenToKVPool):
    """Kunlun DSA/NSA KV pool with int8 index buffer dtype."""

    index_k_with_scale_buffer_dtype = torch.int8
