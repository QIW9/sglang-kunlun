<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# bug: 扩展无需新增页时仍因空闲页张量为空触发 XDNN 错误

## Bug Description · 问题描述

**优先级 P1** · 复测基线 [`6b45561`](https://github.com/QIW9/sglang-kunlun/commit/6b45561853e4d140640b159d0393c95716668d1e) · [`sglang_kunlun/hooks/mem_cache/kunlun_allocator.py`](https://github.com/QIW9/sglang-kunlun/blob/6b45561853e4d140640b159d0393c95716668d1e/sglang_kunlun/hooks/mem_cache/kunlun_allocator.py)

两条请求分别从 124、127 个 token 扩展到 126、128 个 token。每条都能放在已有页内。空闲列表一旦为空，父类的昆仑钩子和昆仑分配器子类都会报 `0 Tensor length`，随后 `alloc_extend_forward` 返回错误码 1。有一个空闲页时结果正确。

## Steps to Reproduce · 复现步骤

用于隔离其他故障的复现基线为 [`fix/kunlun-extend-page-capacity`](https://github.com/QIW9/sglang-kunlun/tree/8aeba8bd9746d362a16e80180f867b8e7730f36d)。

在 B10 的 `fix/kunlun-extend-page-capacity` 上加载插件。先分配两个完整物理页，再用每条请求的实际前缀长度和最后一个已写入槽号模拟追加。循环中的 1 是对照，0 是复现场景。若首个异常中断循环，可单独选择另一个类复测。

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

## Expected Behavior · 预期行为

两个实现应在两种容量下都返回 `[252, 253, 383]`。空闲页数保持不变。若有请求真正跨页且缺少容量，则仍应返回 `None`。本次新增 token 数为零时应返回空张量。

## Additional Context · 补充信息

触发条件是新槽位数大于零、新页需求为零，同时底层空闲列表长度为零。B6 处理单步解码的读宽要求，这里是多 token 扩展算子拒绝空张量。

已有页仍有空位，分配器只需给出页内偏移。用尚有一页空闲的同一输入作为对照。

TencentOS Server 3.2，双卡 P800 OAM，驱动 5.0.21.43。Python 3.10.22，SGLang 0.5.14，PyTorch 2.9.0+cu128 经 torch_xmlir 适配，kunlun_ops 0.1.204，xspeedgate_ops 1.4.0，XCCL 3.1.8.1。

对应的回归测试见 [`test/test_kunlun_extend_allocator.py`](https://github.com/QIW9/sglang-kunlun/blob/a62ed6f9e20b87ea02fd879008b695bb730674e1/test/test_kunlun_extend_allocator.py)。
