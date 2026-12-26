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
"""Check ragged sequence expansion and the SGLang DSA entry point."""

import importlib.util
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch


@pytest.fixture(scope="module", params=["cpu", "cuda"])
def ops(request):
    if request.param == "cuda":
        if (
            importlib.util.find_spec("kunlun_ops") is None
            or not torch.cuda.is_available()
        ):
            pytest.skip("requires the Kunlun runtime and a device")
        from sglang.srt.plugins import load_plugins

        load_plugins()
        from sglang_kunlun.kernels import kernel_ops

        return kernel_ops, request.param

    name = "kunlun_expand_test_ops"
    path = Path(__file__).parents[1] / "sglang_kunlun/kernels/kernel_ops.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(
        sys.modules,
        {
            name: module,
            "xspeedgate_ops": MagicMock(),
            "sglang_kunlun.kernels.dsv4_torch_shim": MagicMock(),
        },
    ):
        spec.loader.exec_module(module)
    return module, request.param


@pytest.mark.parametrize(
    "lengths", [[0], [1, 2, 3], [0, 127, 0, 128, 129], [512, 1, 0, 8, 2049]]
)
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_sequence_expansion(ops, lengths, dtype):
    kernel_ops, device = ops
    starts = [130 + 27 * i for i in range(len(lengths))]
    expected = torch.cat(
        [torch.arange(s, s + length, dtype=dtype) for s, length in zip(starts, lengths)]
    )
    n = len(lengths)
    extend = torch.tensor(lengths + [99], device=device, dtype=torch.int32)
    seq = torch.tensor(starts + [0], device=device, dtype=torch.int32) + extend - 1
    offsets = torch.nn.functional.pad(extend.cumsum(0, dtype=torch.int32), (1, 0))
    out = torch.full((expected.numel(), 2), -1, dtype=dtype, device=device)
    launch = kernel_ops.KernelLauncher("expand", kernel_ops.seqlens_expand_kernel)

    with patch.object(
        torch, "repeat_interleave", wraps=torch.repeat_interleave
    ) as repeat:
        launch[(n,)](extend, seq, offsets, out[:, 0], n, BLOCK=4096)
        if expected.numel():
            assert repeat.call_count == 1
            assert repeat.call_args.kwargs["output_size"] == expected.numel()

    torch.testing.assert_close(out[:, 0].cpu(), expected)
    assert out[:, 1].eq(-1).all()


@pytest.mark.skipif(
    importlib.util.find_spec("kunlun_ops") is None or not torch.cuda.is_available(),
    reason="requires the Kunlun runtime and a device",
)
def test_sglang_expand_triton():
    from sglang.srt.plugins import load_plugins

    load_plugins()
    from sglang.srt.layers.attention.utils import seqlens_expand_triton

    extend = torch.tensor([2, 0, 4, 1], dtype=torch.int32, device="cuda")
    seq = torch.tensor([10, 0, 128, 8096], dtype=torch.int32, device="cuda")
    out = seqlens_expand_triton(extend, seq, 7, 4)
    assert out.dtype == torch.int32
    assert out.tolist() == [9, 10, 125, 126, 127, 128, 8096]
