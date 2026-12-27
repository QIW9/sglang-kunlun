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
"""Call the compatibility APIs independently of the JIT replacements."""

import importlib
import importlib.util

import pytest
import torch


@pytest.mark.skipif(
    importlib.util.find_spec("kunlun_ops") is None or not torch.cuda.is_available(),
    reason="requires the Kunlun runtime and a device",
)
@pytest.mark.parametrize("module", ["sgl_kernel", "sgl_kernel.elementwise"])
@pytest.mark.parametrize("name", ["gelu_and_mul", "gelu_tanh_and_mul", "relu2"])
def test_activation_exports(module, name):
    from sglang.srt.plugins import load_plugins

    load_plugins()
    op = getattr(importlib.import_module(module), name)
    x = torch.randn(3, 256, generator=torch.Generator().manual_seed(98)).half()
    if name == "relu2":
        expected = x.float().relu().square()
    else:
        gate, up = x.float().chunk(2, dim=-1)
        approx = "tanh" if name == "gelu_tanh_and_mul" else "none"
        expected = torch.nn.functional.gelu(gate, approximate=approx) * up

    data = x.cuda()
    out = torch.full_like(expected, float("nan"), device="cuda", dtype=x.dtype)
    assert op(data, out) is out
    for result in (out, op(data)):
        torch.testing.assert_close(
            result.cpu(), expected.half(), atol=0.002, rtol=0.002
        )
    torch.testing.assert_close(data.cpu(), x)
