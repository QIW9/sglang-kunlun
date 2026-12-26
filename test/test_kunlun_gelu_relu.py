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
"""Exercise JIT activation replacements through the SGLang APIs."""

import importlib.util

import pytest
import torch

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("kunlun_ops") is None or not torch.cuda.is_available(),
    reason="requires the Kunlun runtime and a device",
)


@pytest.mark.parametrize("name", ["gelu_and_mul", "gelu_tanh_and_mul", "relu2"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("shape", [(5, 256), (2, 3, 256), (0, 256)])
def test_jit_activation(name, dtype, shape):
    from sglang.srt.plugins import load_plugins

    load_plugins()
    from sglang.jit_kernel import activation
    from sglang.srt.layers.activation import GeluAndMul, ReLU2

    x = torch.randn(shape, generator=torch.Generator().manual_seed(97)).to(dtype)
    if name == "relu2":
        ref = x.float().relu().square()
        layer = ReLU2()
    else:
        approximation = "tanh" if name == "gelu_tanh_and_mul" else "none"
        a, b = x.float().chunk(2, dim=-1)
        ref = torch.nn.functional.gelu(a, approximate=approximation) * b
        layer = GeluAndMul(approximation)

    op = getattr(activation, name)
    y = x.cuda()
    out = torch.full_like(ref, float("nan"), device="cuda", dtype=dtype)
    assert op(y, out) is out
    tol = {torch.bfloat16: 0.016, torch.float16: 0.002, torch.float32: 1e-5}[dtype]
    for got in (out, op(y), layer.forward_cuda(y)):
        torch.testing.assert_close(got.cpu(), ref.to(dtype), rtol=tol, atol=tol)
    torch.testing.assert_close(y.cpu(), x)


@pytest.mark.parametrize("approx", ["none", "tanh"])
@pytest.mark.parametrize("step", [1, 3])
def test_filtered_gelu(approx, step):
    from sglang.srt.plugins import load_plugins

    load_plugins()
    from sglang.jit_kernel.activation import gelu_and_mul, gelu_tanh_and_mul

    x = torch.randn(5, 256, generator=torch.Generator().manual_seed(118))
    op = gelu_and_mul if approx == "none" else gelu_tanh_and_mul
    ids = torch.tensor([-1, 4, -1, 2, 1][: (5 + step - 1) // step], dtype=torch.int32)
    a, b = x.chunk(2, dim=-1)
    expected = torch.nn.functional.gelu(a, approximate=approx) * b
    expected[ids[torch.arange(5) // step] == -1] = -43
    out = torch.full_like(expected, -43, device="cuda")
    assert op(x.cuda(), out, ids.cuda(), step) is out
    torch.testing.assert_close(out.cpu(), expected, rtol=1e-5, atol=1e-5)
