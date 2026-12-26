<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# bug: 扩展分配拒绝 num_new_pages 参数，并在实际缺页时过早调用算子

## Bug Description · 问题描述

**优先级 P1** · 复测基线 [`6b45561`](https://github.com/QIW9/sglang-kunlun/commit/6b45561853e4d140640b159d0393c95716668d1e) · [`sglang_kunlun/hooks/mem_cache/kunlun_allocator.py`](https://github.com/QIW9/sglang-kunlun/blob/6b45561853e4d140640b159d0393c95716668d1e/sglang_kunlun/hooks/mem_cache/kunlun_allocator.py)

页大小为 128、前缀长度为 0、目标长度为 129 时需要 2 页。在只有 1 页的情况下，昆仑子类仍先调用分配算子。即使容量足够，使用父类支持的 `num_new_pages=2` 也会得到 `TypeError: unexpected keyword argument`。

## Steps to Reproduce · 复现步骤

在 main 的 P800 环境中先用测试替身检测错误的调用时机。替身会在调用时主动抛出 `early dispatch`，避免将不足的页表传给真实算子。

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

在同一解释器中单独运行下段，使用恰好两页的真实池。原实现拒绝关键字参数。

```python
exact = Allocator(256, 128, torch.float16, "cuda", None, True)
out = exact.alloc_extend(*args, num_new_pages=2)
assert out.tolist() == list(range(128, 257))
assert exact.available_size() == 0
```

## Expected Behavior · 预期行为

确实缺页时应在调用算子前返回 `None`，保留现有空闲页。容量充足时应接受调用方已计算的页数，按顺序返回全部 129 个槽位。未提供页数时使用 CPU 上的长度计算。

## Additional Context · 补充信息

`PagedTokenToKVPoolAllocator.alloc_extend` 的签名包含可选页数。这里直接验证昆仑子类接口，未将这一问题归因于使用父类的 SWA 模型服务。

测试替换了缺页场景中的算子，以检测是否发生了过早调用。没有向实际算子传入不足的页号列表。

TencentOS Server 3.2，双卡 P800 OAM，驱动 5.0.21.43。Python 3.10.22，SGLang 0.5.14，PyTorch 2.9.0+cu128 经 torch_xmlir 适配，kunlun_ops 0.1.204，xspeedgate_ops 1.4.0，XCCL 3.1.8.1。

对应的回归测试见 [`test/test_kunlun_extend_allocator.py`](https://github.com/QIW9/sglang-kunlun/blob/8aeba8bd9746d362a16e80180f867b8e7730f36d/test/test_kunlun_extend_allocator.py)。
