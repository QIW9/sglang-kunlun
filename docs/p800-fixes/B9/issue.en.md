<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# bug: Enabling paged KV copy fails during Triton warm-up in MHA pool creation

## Bug Description

**Priority P1** · Baseline [`6b45561`](https://github.com/QIW9/sglang-kunlun/commit/6b45561853e4d140640b159d0393c95716668d1e) · [`sglang_kunlun/hooks/mem_cache/kunlun_pools.py`](https://github.com/QIW9/sglang-kunlun/blob/6b45561853e4d140640b159d0393c95716668d1e/sglang_kunlun/hooks/mem_cache/kunlun_pools.py)

With `enable_kv_cache_copy=True`, constructing a Kunlun MHA pool raises `RuntimeError: 0 compatible backends for target (cuda)`. Both 64- and 128-wide values reproduce it. Callers that depend on cache movement cannot reach the copy step.

## Steps to Reproduce

Use this baseline to isolate the failure [`fix/kunlun-paged-kv-layout`](https://github.com/QIW9/sglang-kunlun/tree/48eea544d7a12d82e0cea78066994c4c489b9974).

Use asymmetric storage on main or check out B2 at `fix/kunlun-paged-kv-layout` to isolate equal-width layout issues. Run this on P800. The original code stops in the constructor. The remaining lines check the move after the fix.

```python
import torch
from sglang.srt.plugins import load_plugins

load_plugins()
from types import SimpleNamespace
from sglang_kunlun.hooks.mem_cache.kunlun_pools import KunlunMHATokenToKVPool

pool = KunlunMHATokenToKVPool(
    512, 128, torch.float16, 4, 128, 2, "cuda", False,
    v_head_dim=64, enable_kv_cache_copy=True, enable_alt_stream=False,
)
src = torch.tensor([128, 255, 256, 510, 510], device="cuda")
dst = torch.tensor([256, 510, 255, 128, 639], device="cuda", dtype=torch.int32)
buffers = pool.k_buffer + pool.v_buffer
for i, buf in enumerate(buffers):
    for j, slot in enumerate([128, 255, 256, 510]):
        buf[slot // 128, :, slot % 128].fill_(10 * i + j + 1)
want = [buf[src // 128, :, src % 128].clone() for buf in buffers]
pool.move_kv_cache(dst, src)
for buf, expected in zip(buffers, want):
    assert torch.equal(buf[dst // 128, :, dst % 128], expected)
    assert not buf[0].any()
```

Repeat with `v_head_dim=128`. Use construction with the copy option off as a control.

## Expected Behavior

Pool creation should work with cache movement enabled. A call to `move_kv_cache(tgt_loc, src_loc)` should preserve the original source values even for overlapping locations and repeated sources. Empty input should leave the cache unchanged.

## Additional Context

The parent warms up a Triton implementation for contiguous token rows. The Kunlun axes are page, head, offset and head dimension. Skipping warm-up alone would still leave token IDs addressing the wrong physical rows.

Pages are ordered by head. The data for all heads of one logical token does not form a contiguous memory row.

TencentOS Server 3.2, two P800 OAM devices, driver 5.0.21.43. Python 3.10.22, SGLang 0.5.14, PyTorch 2.9.0+cu128 via torch_xmlir, kunlun_ops 0.1.204, xspeedgate_ops 1.4.0 and XCCL 3.1.8.1.

See the regression test in [`test/test_kunlun_paged_kv.py`](https://github.com/QIW9/sglang-kunlun/blob/7d63795b7e41039c510d88f48eb5c388ee2f4fb2/test/test_kunlun_paged_kv.py).
