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
"""Check flattened indexing across ragged, permuted prefix-cache rows."""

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

    name = "kunlun_prefix_test_ops"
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
    "lengths",
    [
        [0],
        [129],
        [5, 127],
        [0, 3, 0, 257, 8],
        [0, 0, 0, 0],
        [1, 0, 3, 63, 129, 0, 8, 512, 1024],
    ],
)
@pytest.mark.parametrize("wide", [True, False])
def test_chunked_indices(ops, lengths, wide):
    kernel_ops, device = ops
    n = len(lengths)
    width = 1536
    table = (torch.arange((n + 1) * width, dtype=torch.int32) * 3).view(-1, width)
    rows = torch.randperm(n + 1, generator=torch.Generator().manual_seed(271))[:n]
    starts = [127 + (i * 17) % 129 if size else width for i, size in enumerate(lengths)]
    expected = torch.cat(
        [
            table[r, start : start + length]
            for r, start, length in zip(rows, starts, lengths)
        ]
    )
    dtype = torch.int64 if wide else torch.int32
    target = torch.full((expected.numel(), 2), -1, dtype=dtype, device=device)
    lens = torch.tensor(lengths, device=device, dtype=torch.int32)
    cu = torch.nn.functional.pad(lens.cumsum(0, dtype=torch.int32), (1, 0))
    call = kernel_ops.KernelLauncher(
        "prefix", kernel_ops.create_chunked_prefix_cache_kv_indices
    )
    args = (
        table.to(device),
        rows.to(device=device, dtype=dtype),
        torch.tensor(starts, device=device, dtype=torch.int32),
        lens,
        cu,
        target[:, 0],
        width,
    )
    with patch.object(
        torch.Tensor, "item", side_effect=AssertionError("host readback")
    ):
        call[(n,)](*args)
    torch.testing.assert_close(target[:, 0].cpu(), expected.to(dtype))
    assert target[:, 1].eq(-1).all()


@pytest.mark.skipif(
    importlib.util.find_spec("kunlun_ops") is None or not torch.cuda.is_available(),
    reason="requires the Kunlun runtime and a device",
)
def test_upstream_prefix_mixin(monkeypatch):
    from types import SimpleNamespace

    from sglang.srt.plugins import load_plugins

    load_plugins()
    device = "cuda"
    from sglang.srt.model_executor import forward_batch_deepseek_mha_mixin as mod

    table = torch.arange(6 * 2048, dtype=torch.int32, device=device).view(6, -1)
    monkeypatch.setattr(
        mod, "get_req_to_token_pool", lambda: SimpleNamespace(req_to_token=table)
    )
    rows = [4, 2, 1, 5]
    prefix = [129, 512, 0, 257]
    b = SimpleNamespace(
        batch_size=4,
        num_prefix_chunks=4,
        req_pool_indices=torch.tensor(rows, device=device),
    )
    cls = mod.ForwardBatchDeepSeekMHAMixin
    b.prefix_chunk_starts, lens = cls.get_prefix_chunk_seq_lens(
        b, torch.tensor(prefix, device=device), 4, 128
    )
    b.prefix_chunk_seq_lens = lens
    b.prefix_chunk_cu_seq_lens = torch.nn.functional.pad(
        lens.cumsum(1, dtype=torch.int32), (1, 0)
    )
    b.prefix_chunk_num_tokens = lens.cpu().sum(1).tolist()
    cls.prepare_chunked_kv_indices(b, device)
    ref = table.cpu()
    for i, actual in enumerate(b.prefix_chunk_kv_indices):
        expected = torch.cat(
            [
                ref[row, i * 128 : min(total, (i + 1) * 128)]
                for row, total in zip(rows, prefix)
            ]
        )
        torch.testing.assert_close(actual.cpu(), expected)
