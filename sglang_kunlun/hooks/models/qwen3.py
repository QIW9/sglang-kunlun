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
"""Opt-in fused QKV split, RMSNorm and NeoX RoPE for dense FP16 Qwen3.

Set SGLANG_KUNLUN_QWEN3_FUSED_ROPE=1 before starting a TP2 service.
The packed FP32 table needs 40 MiB for 40,960 positions of width 128.
"""

import logging
import weakref

import torch
from sglang.srt.layers.rotary_embedding.base import RotaryEmbedding
from sglang.srt.plugins.hook_registry import HookType, plugin_hook

logger = logging.getLogger(__name__)


def _packed_table(rope):
    cache = rope.cos_sin_cache
    # Inference tensors have no version counter. A cached derivative could
    # become stale after an in-place update, so leave these on the native path.
    if torch.is_inference(cache):
        return None
    entry = getattr(rope, "_kunlun_packed_table", None)
    version = cache._version
    if entry is not None:
        source, prev, table = entry
        if (
            source() is cache
            and prev == version
            and table.device == cache.device
            and table.shape[2] == cache.shape[0]
        ):
            return table
    if cache.is_cuda and torch.cuda.is_current_stream_capturing():
        return None

    # The two-dimensional SGLang table stores [cos | sin]. This operator
    # expects the cosine and sine planes separately, repeated across halves.
    cos, sin = cache.chunk(2, dim=-1)
    table = torch.stack((cos, sin)).repeat(1, 1, 2).unsqueeze(1).float()
    rope._kunlun_packed_table = (weakref.ref(cache), version, table)
    logger.info("Prepared fused Qwen3 NeoX table for %d positions", cache.shape[0])
    return table


def _supported(layer, positions, hidden_states):
    rope = layer.rotary_emb
    if type(rope) is not RotaryEmbedding or not rope.is_neox_style:
        return False
    cache = rope.cos_sin_cache
    return (
        hidden_states.is_cuda
        and hidden_states.ndim == 2
        and hidden_states.dtype == torch.float16
        and (layer.num_heads, hidden_states.shape[1]) in ((8, 1024), (16, 2560))
        and layer.total_num_heads == layer.num_heads * 2
        and layer.total_num_kv_heads == 8
        and layer.num_kv_heads == 4
        and layer.head_dim == rope.rotary_dim == 128
        and layer.qkv_proj.quant_config is None
        and positions.ndim == 1
        and positions.numel() == hidden_states.shape[0] > 0
        and positions.dtype in (torch.int32, torch.int64)
        and positions.device == hidden_states.device == cache.device
        and cache.ndim == 2
        and cache.shape[1] == 128
        and cache.dtype in (torch.float16, torch.float32)
        and cache.is_contiguous()
        and layer.q_norm.variance_epsilon == layer.k_norm.variance_epsilon
        and layer.q_norm.weight.dtype == layer.k_norm.weight.dtype == torch.float16
    )


@plugin_hook(
    target="sglang.srt.models.qwen3.Qwen3Attention.forward_prepare_native",
    type=HookType.AROUND,
)
def _prepare_qkv(original_fn, self, positions, hidden_states):
    if getattr(self, "_kunlun_fusion_failed", False) or not _supported(
        self, positions, hidden_states
    ):
        return original_fn(self, positions, hidden_states)

    import kunlun_ops

    run = getattr(kunlun_ops, "split_norm_rope_neox2", None)
    if run is None:
        return original_fn(self, positions, hidden_states)
    packed = _packed_table(self.rotary_emb)
    if packed is None:
        return original_fn(self, positions, hidden_states)

    qkv, _ = self.qkv_proj(hidden_states)
    n, heads, kv, dim = (
        positions.numel(),
        self.num_heads,
        self.num_kv_heads,
        self.head_dim,
    )
    q = qkv.new_empty(n, heads, dim)
    k = qkv.new_empty(n, kv, dim)
    v = torch.empty_like(k)
    try:
        status = run(
            q,
            k,
            v,
            qkv.view(n, heads + 2 * kv, dim),
            packed,
            self.q_norm.weight,
            self.k_norm.weight,
            positions.contiguous(),
            n,
            packed.shape[2],
            heads,
            kv,
            dim,
            dim,
            cache_align_to_gpu=False,
            eps=self.q_norm.variance_epsilon,
        )
        if status != 0:
            raise RuntimeError(f"split_norm_rope_neox2 returned {status}")
    except (RuntimeError, TypeError, NotImplementedError) as error:
        # A failed launch may leave partially filled outputs. Never expose
        # them to the caller or retry the same unsupported kernel every step.
        self._kunlun_fusion_failed = True
        logger.warning("Disabling fused Qwen3 RoPE for this layer (%s)", error)
        return original_fn(self, positions, hidden_states)
    return q.view(n, self.q_size), k.view(n, self.kv_size), v.view(n, self.kv_size)
