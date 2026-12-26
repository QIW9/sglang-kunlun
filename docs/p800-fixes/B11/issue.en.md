<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# bug: Partial draft KV commits dispatch to an incompatible Triton path

## Bug Description

**Priority P1** · Baseline [`6b45561`](https://github.com/QIW9/sglang-kunlun/commit/6b45561853e4d140640b159d0393c95716668d1e) · [`sglang_kunlun/hooks/mem_cache/kunlun_pools.py`](https://github.com/QIW9/sglang-kunlun/blob/6b45561853e4d140640b159d0393c95716668d1e/sglang_kunlun/hooks/mem_cache/kunlun_pools.py)

Each of two requests has three candidate slots. Only one row of the first and two rows of the second should be committed. `set_kv_buffer_prefix_valid` enters the parent’s contiguous-row writer and P800 raises `0 compatible backends for target (cuda)`. Ordinary full-batch writes miss this API.

## Steps to Reproduce

Use this baseline to isolate the failure [`fix/kunlun-paged-kv-layout`](https://github.com/QIW9/sglang-kunlun/tree/48eea544d7a12d82e0cea78066994c4c489b9974).

Use B2 at `fix/kunlun-paged-kv-layout` to isolate the equal-width layout. Fill all slots with 7 and commit the two prefixes across a page boundary. The original code fails at the writer call.

```python
import torch
from sglang.srt.plugins import load_plugins

load_plugins()
from types import SimpleNamespace
from sglang_kunlun.hooks.mem_cache.kunlun_pools import KunlunMHATokenToKVPool

pool = KunlunMHATokenToKVPool(
    512, 128, torch.float16, 4, 128, 2, "cuda", False, enable_alt_stream=False,
)
slots = torch.tensor([[128, 129, 130], [255, 256, 257]], device="cuda")
commit = torch.tensor([1, 2], device="cuda")
k = torch.ones((6, 4, 128), device="cuda", dtype=torch.float16)
for buf in pool.k_buffer + pool.v_buffer:
    buf.fill_(7)
pool.set_kv_buffer_prefix_valid(SimpleNamespace(layer_id=0), slots, commit, k, -k)
for buf, live in zip(pool.get_kv_buffer(0), (1, -1)):
    expected = torch.full_like(buf, 7)
    for slot in (128, 255, 256):
        expected[slot // 128, :, slot % 128] = live
    assert torch.equal(buf, expected)
assert all((buf == 7).all() for buf in pool.get_kv_buffer(1))
```

Repeat with all-zero and full lengths, adjusting the expected slot set accordingly. The linked tests exercise both CPU and device length tensors.

## Expected Behavior

Only slots 128, 255 and 256 in layer 0 should change. Slots 129, 130 and 257, every other slot and all other layers should retain their previous values. All-zero lengths should avoid a write.

## Additional Context

The method supports dense draft blocks with a different accepted prefix for each request, as in partial DFlash commits. Writing all flattened locations would overwrite unaccepted suffixes.

Uncommitted rows can still point to existing cache entries. The test fills all slots with a sentinel and checks untouched regions.

TencentOS Server 3.2, two P800 OAM devices, driver 5.0.21.43. Python 3.10.22, SGLang 0.5.14, PyTorch 2.9.0+cu128 via torch_xmlir, kunlun_ops 0.1.204, xspeedgate_ops 1.4.0 and XCCL 3.1.8.1.

See the regression test in [`test/test_kunlun_partial_kv_commit.py`](https://github.com/QIW9/sglang-kunlun/blob/c28efd9707f3e56a7988dc95a4a2d67062f53fd3/test/test_kunlun_partial_kv_commit.py).
