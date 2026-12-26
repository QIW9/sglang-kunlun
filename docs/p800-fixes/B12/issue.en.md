<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# bug: XDNN rejects an empty free list for extensions that need no new pages

## Bug Description

**Priority P1** · Baseline [`6b45561`](https://github.com/QIW9/sglang-kunlun/commit/6b45561853e4d140640b159d0393c95716668d1e) · [`sglang_kunlun/hooks/mem_cache/kunlun_allocator.py`](https://github.com/QIW9/sglang-kunlun/blob/6b45561853e4d140640b159d0393c95716668d1e/sglang_kunlun/hooks/mem_cache/kunlun_allocator.py)

Two sequences grow from 124 and 127 tokens to 126 and 128. Both fit in their current pages. With an empty free list, both the Kunlun hook on the parent and the Kunlun subclass report `0 Tensor length` followed by status 1 from `alloc_extend_forward`. A control with one free page works.

## Steps to Reproduce

Use this baseline to isolate the failure [`fix/kunlun-extend-page-capacity`](https://github.com/QIW9/sglang-kunlun/tree/8aeba8bd9746d362a16e80180f867b8e7730f36d).

Load the plugin at B10 on `fix/kunlun-extend-page-capacity`. Reserve two physical pages, then pass the actual prefix lengths and last occupied slots. The loop uses one free page as a control and zero as the failing case. Select the other class separately if the first exception stops the loop.

```python
import torch
from sglang.srt.plugins import load_plugins

load_plugins()
from sglang_kunlun.hooks.mem_cache.kunlun_allocator import (
    KunlunPagedTokenToKVPoolAllocator as Allocator,
)
from sglang.srt.mem_cache.allocator import PagedTokenToKVPoolAllocator as Parent

for cls in (Parent, Allocator):
    for free in (1, 0):
        pool = cls((2 + free) * 128, 128, torch.float16, "cuda", None, False)
        pool.alloc(256)
        p, s = torch.tensor([124, 127]), torch.tensor([126, 128])
        last = torch.tensor([251, 382], device="cuda", dtype=torch.int32)
        out = pool.alloc_extend(p.cuda(), p, s.cuda(), s, last, 3)
        print(cls.__name__, free, out.tolist(), pool.available_size())
        assert out.tolist() == [252, 253, 383]
        assert pool.available_size() == free * 128
```

## Expected Behavior

Both allocators should return `[252, 253, 383]` at either capacity and consume no pages. A real shortage on a boundary crossing should still return `None`. A zero-token extension should return an empty tensor.

## Additional Context

This case combines positive token demand, zero new-page demand and an empty free list. B6 concerns read width during single-step decode. Here the multi-token extend operator rejects a zero-length tensor.

The current pages still have space and only in-page offsets are needed. Use the same input with one free page as the control.

TencentOS Server 3.2, two P800 OAM devices, driver 5.0.21.43. Python 3.10.22, SGLang 0.5.14, PyTorch 2.9.0+cu128 via torch_xmlir, kunlun_ops 0.1.204, xspeedgate_ops 1.4.0 and XCCL 3.1.8.1.

See the regression test in [`test/test_kunlun_extend_allocator.py`](https://github.com/QIW9/sglang-kunlun/blob/a62ed6f9e20b87ea02fd879008b695bb730674e1/test/test_kunlun_extend_allocator.py).
