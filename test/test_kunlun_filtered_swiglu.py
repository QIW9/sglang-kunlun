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
"""Check SGLang's per-token and per-block expert activation masks."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch


def load_ops():
    name = "kunlun_filtered_test_ops"
    src = Path(__file__).parents[1] / "sglang_kunlun/kernels/kernel_ops.py"
    spec = importlib.util.spec_from_file_location(name, src)
    ops = importlib.util.module_from_spec(spec)
    with patch.dict(
        sys.modules,
        {
            name: ops,
            "xspeedgate_ops": MagicMock(),
            "sglang_kunlun.kernels.dsv4_torch_shim": MagicMock(),
        },
    ):
        spec.loader.exec_module(ops)
    return ops


def reference(x):
    gate, up = x.float().chunk(2, dim=-1)
    return (torch.nn.functional.silu(gate) * up).to(x.dtype)


@pytest.mark.parametrize(
    "step, ids", [(1, [4, -1, -1, 0, 2]), (2, [-1, 4, -1]), (8, [-1])]
)
def test_filtered_output_keeps_skipped_rows(step, ids):
    ops = load_ops()
    x = torch.randn(5, 128, generator=torch.Generator().manual_seed(84))
    experts = torch.tensor(ids, dtype=torch.int32)
    out = torch.full((5, 64), -123.0)
    mask = experts[torch.arange(5) // step] != -1
    expected = out.clone()
    expected[mask] = reference(x)[mask]

    def swiglu(x, y):
        y.copy_(reference(x))

    with patch.dict(sys.modules, {"kunlun_ops": SimpleNamespace(swiglu=swiglu)}):
        result = ops.silu_and_mul(x, out, experts, step)
        assert result is out
        torch.testing.assert_close(result, expected)
        allocated = ops.silu_and_mul(x, expert_ids=experts, expert_step=step)
        torch.testing.assert_close(allocated[mask], expected[mask])
        torch.testing.assert_close(ops.silu_and_mul(x), reference(x))


@pytest.mark.skipif(
    importlib.util.find_spec("kunlun_ops") is None or not torch.cuda.is_available(),
    reason="requires the Kunlun runtime and a device",
)
@pytest.mark.parametrize("step", [1, 2, 8])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("shape", [(5, 256), (2, 3, 256)])
def test_filtered_swiglu_on_device(step, dtype, shape):
    from sglang.srt.plugins import load_plugins

    load_plugins()
    from sglang.jit_kernel.activation import silu_and_mul

    x = torch.randn(shape, generator=torch.Generator().manual_seed(229)).to(dtype)
    n = x.numel() // x.shape[-1]
    experts = torch.tensor(
        [-1, 2, 4, -1, 0, 5][: (n + step - 1) // step], dtype=torch.int32
    )
    mask = experts[torch.arange(n) // step] != -1
    expected = reference(x)
    expected.view(n, -1)[~mask] = -77
    out = torch.full_like(expected, -77, device="cuda")
    got = silu_and_mul(x.cuda(), out, experts.cuda(), step)
    assert got is out
    cpu = got.cpu()
    assert cpu.view(n, -1)[~mask].eq(-77).all()
    tol = 0.016 if dtype == torch.bfloat16 else 0.002
    torch.testing.assert_close(cpu, expected, rtol=tol, atol=tol)


@pytest.mark.parametrize("step,count", [(0, 5), (2, 2)])
def test_invalid_expert_layout(step, count):
    ops = load_ops()
    x = torch.randn(5, 128)
    with pytest.raises(ValueError):
        ops.silu_and_mul(
            x, expert_ids=torch.zeros(count, dtype=torch.int32), expert_step=step
        )
