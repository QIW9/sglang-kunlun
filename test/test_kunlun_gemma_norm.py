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
"""Check the Gemma norm call sites used by Qwen3-Next on Kunlun."""

import importlib
import importlib.util

import pytest
import torch


@pytest.mark.skipif(
    importlib.util.find_spec("kunlun_ops") is None or not torch.cuda.is_available(),
    reason="needs a Kunlun device and kunlun_ops",
)
@pytest.mark.parametrize("module", ["sgl_kernel", "sgl_kernel.elementwise"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("fused", [False, True])
def test_gemma_norm(module, dtype, fused):
    from sglang.srt.plugins import load_plugins

    load_plugins()
    ops = importlib.import_module(module)
    gen = torch.Generator().manual_seed(770)
    x, residual = torch.randn(2, 4, 2048, generator=gen).to(dtype).unbind()
    weight = torch.linspace(-1, 1, 2048).to(dtype)
    data, skip, scale = x.cuda(), residual.cuda(), weight.cuda()
    eps = 1e-5
    if fused:
        result = ops.gemma_fused_add_rmsnorm(data, skip, scale, eps)
        assert result is None
        torch.testing.assert_close(skip.cpu(), x + residual, rtol=0, atol=0)
        y = (
            (x + residual).float()
            if dtype == torch.bfloat16
            else x.float() + residual.float()
        )
        out = data
    else:
        out = ops.gemma_rmsnorm(data, scale, eps)
        assert out.data_ptr() != data.data_ptr()
        torch.testing.assert_close(data.cpu(), x, rtol=0, atol=0)
        y = x.float()
    torch.testing.assert_close(scale.cpu(), weight, rtol=0, atol=0)
    ref = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + eps)
    ref = ref * (1.0 + weight.float())
    tol = 0.01 if dtype == torch.bfloat16 else 0.002
    torch.testing.assert_close(out.cpu(), ref.to(dtype), rtol=tol, atol=tol)
