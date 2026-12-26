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
"""Exercise the contiguous EAGLE cache-location writer."""

import importlib.util
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch


def test_draft_cache_locations_are_written_back(monkeypatch):
    # Model the vendor's in-place INT32 output without requiring a device.
    name = "kunlun_draft_test_ops"
    path = Path(__file__).parents[1] / "sglang_kunlun/kernels/kernel_ops.py"
    spec = importlib.util.spec_from_file_location(name, path)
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

    def fill(req, table, lengths, dest, width, k, steps):
        assert dest.dtype == torch.int32
        assert (width, k, steps) == (8, 1, 2)
        dest.copy_(torch.tensor([9, 10, 3, 4], dtype=torch.int32))

    monkeypatch.setattr(
        torch.ops.xspeedgate_ops,
        "assign_draft_cache_locs_page_size_1",
        fill,
        raising=False,
    )
    out = torch.full((4,), -1, dtype=torch.int64)
    ops.assign_draft_cache_locs_page_size_1(
        torch.tensor([1, 0]),
        torch.arange(16, dtype=torch.int32).view(2, 8),
        torch.tensor([1, 3]),
        out,
        8,
        1,
        2,
    )
    assert out.tolist() == [9, 10, 3, 4]


@pytest.mark.skipif(
    importlib.util.find_spec("xspeedgate_ops") is None or not torch.cuda.is_available(),
    reason="requires the Kunlun runtime and a device",
)
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("topk,steps", [(1, 3), (2, 4), (1, 1)])
def test_sglang_contiguous_draft_locations(dtype, topk, steps):
    from sglang.srt.plugins import load_plugins

    load_plugins()
    from sglang.srt.speculative.triton_ops.cache_locs import (
        assign_draft_cache_locs_contiguous,
    )

    width = 256
    table = torch.arange(4 * width, dtype=torch.int32).view(4, width) + 100
    req = torch.tensor([2, 0, 3], dtype=torch.int64)
    lengths = torch.tensor([127, 0, 24], dtype=torch.int64)
    n = topk * steps
    expected = torch.cat([table[r, pos : pos + n] for r, pos in zip(req, lengths)])
    out = torch.full((len(req) * n,), -1, device="cuda", dtype=dtype)
    assign_draft_cache_locs_contiguous[(len(req),)](
        req.cuda(), table.cuda(), lengths.cuda(), out, width, topk, steps
    )
    torch.testing.assert_close(out.cpu(), expected.to(dtype))
