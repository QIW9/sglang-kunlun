<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# bug: Extend rejects num_new_pages and dispatches before checking a real shortage

## Bug Description

**Priority P1** · Baseline [`6b45561`](https://github.com/QIW9/sglang-kunlun/commit/6b45561853e4d140640b159d0393c95716668d1e) · [`sglang_kunlun/hooks/mem_cache/kunlun_allocator.py`](https://github.com/QIW9/sglang-kunlun/blob/6b45561853e4d140640b159d0393c95716668d1e/sglang_kunlun/hooks/mem_cache/kunlun_allocator.py)

With a page size of 128, a zero prefix and a target length of 129, the batch needs two pages. The Kunlun subclass still dispatches with only one available. Even with sufficient capacity, the parent API’s `num_new_pages=2` causes a `TypeError: unexpected keyword argument`.

## Steps to Reproduce

On main with P800, first replace the operation with a test double. Its `early dispatch` assertion detects an unsafe call without passing an undersized page list to the real kernel.

```python
import torch
from sglang.srt.plugins import load_plugins

load_plugins()
from sglang_kunlun.hooks.mem_cache.kunlun_allocator import (
    KunlunPagedTokenToKVPoolAllocator as Allocator,
)
from unittest.mock import Mock, patch
from sglang_kunlun.hooks.mem_cache import kunlun_allocator as module

p, s = torch.tensor([0]), torch.tensor([129])
last = torch.tensor([-1], device="cuda", dtype=torch.int32)
args = (p.cuda(), p, s.cuda(), s, last, 129)
small = Allocator(128, 128, torch.float16, "cuda", None, True)
op = Mock(side_effect=AssertionError("early dispatch"))
with patch.object(module, "_select_alloc_extend_func", return_value=op):
    assert small.alloc_extend(*args) is None
    op.assert_not_called()
    assert small.available_size() == 128
```

Separately run the following block in the same interpreter with exactly two pages. The original method rejects the keyword.

```python
exact = Allocator(256, 128, torch.float16, "cuda", None, True)
out = exact.alloc_extend(*args, num_new_pages=2)
assert out.tolist() == list(range(128, 257))
assert exact.available_size() == 0
```

## Expected Behavior

Return `None` before dispatch on a true shortage and keep the free list intact. When capacity is sufficient, accept the precomputed count and return all 129 slots in order. Compute demand from CPU lengths when the caller omits the count.

## Additional Context

`PagedTokenToKVPoolAllocator.alloc_extend` has an optional page count. The reproduction directly exercises the Kunlun subclass. It does not assert a serving failure in SWA models that use the parent.

A test double records early dispatch on a shortage. The real operator did not receive an undersized page list.

TencentOS Server 3.2, two P800 OAM devices, driver 5.0.21.43. Python 3.10.22, SGLang 0.5.14, PyTorch 2.9.0+cu128 via torch_xmlir, kunlun_ops 0.1.204, xspeedgate_ops 1.4.0 and XCCL 3.1.8.1.

See the regression test in [`test/test_kunlun_extend_allocator.py`](https://github.com/QIW9/sglang-kunlun/blob/8aeba8bd9746d362a16e80180f867b8e7730f36d/test/test_kunlun_extend_allocator.py).
