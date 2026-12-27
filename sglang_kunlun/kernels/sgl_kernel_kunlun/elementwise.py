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
"""Kunlun-backed implementations for selected ``sgl_kernel.elementwise`` APIs."""

from __future__ import annotations

from typing import Optional

import torch


def _check_shape(input: torch.Tensor, output: torch.Tensor) -> None:
    assert input.ndim == output.ndim, f"{input.ndim} != {output.ndim}"
    assert (
        input.shape[:-1] == output.shape[:-1]
    ), f"{input.shape[:-1]} != {output.shape[:-1]}"
    assert (
        input.shape[-1] == 2 * output.shape[-1]
    ), f"{input.shape[-1]} != {2 * output.shape[-1]}"


def silu_and_mul(
    input: torch.Tensor, out: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """Apply SiLU to the first half of input and multiply with the second half."""
    if input.shape[-1] * input.dtype.itemsize % 16 != 0:
        raise ValueError("The pointers must be multiple of 16 bytes.")
    if out is not None:
        _check_shape(input, out)
    else:
        out = torch.empty(
            input.shape[:-1] + (input.shape[-1] // 2,),
            device=input.device,
            dtype=input.dtype,
        )

    import kunlun_ops

    kunlun_ops.swiglu(
        x=input,
        y=out,
    )
    return out


# Import the registry only at call time. During stub installation it would
# import SGLang layers before the MoE custom op schemas have been defined.
def gelu_and_mul(
    input: torch.Tensor, out: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """Apply exact GELU gating through the Kunlun JIT replacement."""
    from sglang_kunlun.kernels.kernel_ops import gelu_and_mul as impl

    return impl(input, out)


def gelu_tanh_and_mul(
    input: torch.Tensor, out: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """Apply tanh-approximated GELU gating."""
    from sglang_kunlun.kernels.kernel_ops import gelu_tanh_and_mul as impl

    return impl(input, out)


def relu2(input: torch.Tensor, out: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Apply squared ReLU without changing the last dimension."""
    from sglang_kunlun.kernels.kernel_ops import relu2 as impl

    return impl(input, out)
