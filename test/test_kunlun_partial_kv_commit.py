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
"""Test committing per-request prefixes of a dense draft KV batch."""

import importlib.util
from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("kunlun_ops") is None or not torch.cuda.is_available(),
    reason="requires the Kunlun runtime and a device",
)


@pytest.fixture
def pool():
    from sglang.srt.plugins import load_plugins

    load_plugins()
    from sglang_kunlun.hooks.mem_cache.kunlun_pools import KunlunMHATokenToKVPool

    return KunlunMHATokenToKVPool(
        512, 128, torch.float16, 4, 128, 2, "cuda", False, enable_alt_stream=False
    )


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("lengths", [[0, 1, 2], [3, 3, 3], [0, 0, 0]])
def test_only_committed_slots_are_written(pool, device, lengths):
    slots = torch.tensor(
        [[128, 129, 130], [255, 256, 257], [510, 511, 512]], device=device
    )
    counts = torch.tensor(lengths, dtype=torch.int32, device=device)
    keys = torch.arange(9 * 4 * 128).reshape(9, 4, 128).remainder(991).half().cuda()
    values = -keys
    for buf in pool.k_buffer + pool.v_buffer:
        buf.fill_(7)
    pool.set_kv_buffer_prefix_valid(
        SimpleNamespace(layer_id=0), slots, counts, keys, values, layer_id_override=1
    )
    for buf, src in zip(pool.get_kv_buffer(1), (keys, values)):
        expected = torch.full_like(buf, 7)
        for i, length in enumerate(lengths):
            for j in range(length):
                block, offset = divmod(slots[i, j].item(), 128)
                expected[block, :, offset] = src[i * 3 + j]
        assert torch.equal(buf, expected)
    for buf in pool.get_kv_buffer(0):
        assert (buf == 7).all()


def test_validate_dense_batch(pool):
    slots = torch.tensor([[128, 129, 130], [255, 256, 257]])
    layer = SimpleNamespace(layer_id=0)
    rows = torch.zeros(6, 4, 128, device="cuda", dtype=torch.float16)
    commit = torch.tensor([1, 2])
    with pytest.raises(ValueError, match="loc_2d"):
        pool.set_kv_buffer_prefix_valid(layer, slots.flatten(), commit, rows, rows)
    with pytest.raises(ValueError, match="commit_lens"):
        pool.set_kv_buffer_prefix_valid(layer, slots, commit[:1], rows, rows)
    with pytest.raises(ValueError, match="rows"):
        pool.set_kv_buffer_prefix_valid(layer, slots, commit, rows, rows[:1])
    pool.set_kv_buffer_prefix_valid(layer, slots[:0], commit[:0], rows[:0], rows[:0])
