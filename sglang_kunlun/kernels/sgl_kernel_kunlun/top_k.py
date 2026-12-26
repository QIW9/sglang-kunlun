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
"""Kunlun implementations of sgl_kernel top-k operations.

The MoE routing helpers write directly to the output buffers allocated by
SGLang. The speculative ``fast_topk`` fallback uses PyTorch.

``fast_topk_v2``, ``fast_topk_transform_fused``, and
``fast_topk_transform_ragged_fused`` rely on CUDA kernels
(``torch.ops.sgl_kernel.*``) that are only available in the CUDA
sgl_kernel build and are part of the NSA (Native Sparse Attention) path.
Those functions are intentionally left as stubs in ``_sgl_kernel_stub.py``
and will raise ``NotImplementedError`` if reached.
"""

import torch


def fast_topk(values, topk, dim):
    if topk == 1:
        return torch.max(values, dim=dim, keepdim=True)
    else:
        return torch.topk(values, topk, dim=dim)


def _write_topk(weights, ids, scores, renormalize, bias):
    # A correction bias changes expert selection only.
    ranked = scores if bias is None else scores + bias.float()
    indices = ranked.topk(weights.shape[1], dim=-1).indices
    values = scores.gather(1, indices)
    if renormalize:
        values /= values.sum(-1, keepdim=True).clamp_min_(1e-20)
    weights.copy_(values)
    ids.copy_(indices)


def topk_softmax(
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    gating_output: torch.Tensor,
    renormalize: bool = False,
    moe_softcapping: float = 0.0,
    correction_bias: torch.Tensor | None = None,
) -> None:
    """Write softmax route weights and expert IDs to SGLang's output buffers."""
    if not gating_output.numel():
        return
    tokens, experts = gating_output.shape
    if (
        gating_output.is_cuda
        and correction_bias is None
        and not moe_softcapping
        and experts <= 480
        and 0 < topk_weights.shape[1] <= min(8, experts)
        and topk_weights.shape == topk_ids.shape
        and topk_weights.shape[0] == tokens
        and topk_weights.dtype == torch.float32
        and topk_ids.dtype == torch.int32
        and topk_weights.is_contiguous()
        and topk_ids.is_contiguous()
    ):
        import kunlun_ops

        # With block statistics the P800 kernels accept at most 480 experts.
        op = (
            kunlun_ops.moe_softmax_topk_norm
            if renormalize
            else kunlun_ops.moe_softmax_topk
        )
        stats = torch.empty(12, experts, dtype=torch.int32, device=gating_output.device)
        op(gating_output.contiguous(), topk_weights, topk_ids, stats)
        return
    logits = gating_output.float()
    if moe_softcapping > 0:
        logits = (logits / moe_softcapping).tanh() * moe_softcapping
    _write_topk(
        topk_weights, topk_ids, logits.softmax(-1), renormalize, correction_bias
    )


def topk_sigmoid(
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    gating_output: torch.Tensor,
    renormalize: bool = False,
    correction_bias: torch.Tensor | None = None,
) -> None:
    """Write sigmoid route weights, using any bias only for selection."""
    if not gating_output.numel():
        return
    _write_topk(
        topk_weights,
        topk_ids,
        gating_output.float().sigmoid(),
        renormalize,
        correction_bias,
    )


def moe_fused_gate(
    input_tensor,
    bias,
    num_expert_group,
    topk_group,
    topk,
    num_fused_shared_experts,
    routed_scaling_factor,
    apply_routed_scaling_factor_on_output,
):
    """Kunlun implementation of ``sgl_kernel.moe_fused_gate``."""

    import kunlun_ops

    if num_fused_shared_experts != 0:
        raise NotImplementedError(
            "Kunlun moe_fused_gate does not support fused shared experts"
        )

    num_tokens, num_experts = input_tensor.shape
    topk_weights = torch.empty(
        num_tokens, topk, dtype=torch.float32, device=input_tensor.device
    )
    topk_ids = torch.empty(
        num_tokens, topk, dtype=torch.int32, device=input_tensor.device
    )
    if num_tokens == 0:
        return topk_weights, topk_ids

    block_statistic = torch.empty(
        12, num_experts, dtype=torch.int32, device=input_tensor.device
    )
    kunlun_ops.moe_sigmoid_group_topk_norm(
        x=input_tensor,
        topk_index=topk_ids,
        norm_score=topk_weights,
        block_statistic=block_statistic,
        bias=bias.float(),
        scale=(routed_scaling_factor if apply_routed_scaling_factor_on_output else 1.0),
        n_group=num_expert_group,
        topk_group=topk_group,
    )
    return topk_weights, topk_ids


def kimi_k2_moe_fused_gate(
    input: torch.Tensor,
    bias: torch.Tensor,
    topk: int,
    renormalize: bool,
    routed_scaling_factor: float | None = 1.0,
    apply_routed_scaling_factor_on_output: bool = False,
):
    """Route Kimi K2 tokens using the Kunlun sigmoid gate."""
    import kunlun_ops

    tokens, experts = input.shape
    weights = torch.empty(tokens, topk, dtype=torch.float32, device=input.device)
    ids = torch.empty(tokens, topk, dtype=torch.int32, device=input.device)
    if tokens == 0:
        return weights, ids

    stats = torch.empty(12, experts, dtype=torch.int32, device=input.device)
    scale = 1.0 if routed_scaling_factor is None else routed_scaling_factor
    kunlun_ops.moe_fused_gate_kimi_k2(
        input.float().contiguous(),
        bias.float().contiguous(),
        ids,
        weights,
        stats,
        topk,
        renormalize,
        scale,
        apply_routed_scaling_factor_on_output,
    )
    return weights, ids
