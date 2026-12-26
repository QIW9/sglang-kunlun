<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# bug: 按请求提交部分草稿 KV 时进入不兼容的 Triton 路径

## Bug Description · 问题描述

**优先级 P1** · 复测基线 [`6b45561`](https://github.com/QIW9/sglang-kunlun/commit/6b45561853e4d140640b159d0393c95716668d1e) · [`sglang_kunlun/hooks/mem_cache/kunlun_pools.py`](https://github.com/QIW9/sglang-kunlun/blob/6b45561853e4d140640b159d0393c95716668d1e/sglang_kunlun/hooks/mem_cache/kunlun_pools.py)

两条请求各有 3 个候选槽位，只需提交第 1 条的 1 行和第 2 条的 2 行。`set_kv_buffer_prefix_valid` 进入父类的连续行写入路径，P800 抛出 `0 compatible backends for target (cuda)`。普通的整批写入测试覆盖不到该接口。

## Steps to Reproduce · 复现步骤

用于隔离其他故障的复现基线为 [`fix/kunlun-paged-kv-layout`](https://github.com/QIW9/sglang-kunlun/tree/48eea544d7a12d82e0cea78066994c4c489b9974)。

使用 B2 的 `fix/kunlun-paged-kv-layout` 排除等维布局问题。将每个槽位置为 7，再提交跨越页边界的两个前缀。原版会在写入调用处报错。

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

分别将提交长度改为全零和整行长度，按同样方法检查各槽位。下方测试还覆盖了 CPU 和设备侧的长度张量。

## Expected Behavior · 预期行为

仅第 0 层的 128、255、256 三个槽位应更新。129、130、257、其他槽位和其他层应保持原值。提交长度全部为零时不应调用写入算子。

## Additional Context · 补充信息

该接口用于按每行有效长度提交稠密草稿，例如 DFlash 的部分提交。直接将所有槽位展平后写回会覆盖未接受的后缀。

无效行可能仍指向已有缓存，测试在所有槽位写入哨兵值以检查未提交区域。

TencentOS Server 3.2，双卡 P800 OAM，驱动 5.0.21.43。Python 3.10.22，SGLang 0.5.14，PyTorch 2.9.0+cu128 经 torch_xmlir 适配，kunlun_ops 0.1.204，xspeedgate_ops 1.4.0，XCCL 3.1.8.1。

对应的回归测试见 [`test/test_kunlun_partial_kv_commit.py`](https://github.com/QIW9/sglang-kunlun/blob/c28efd9707f3e56a7988dc95a4a2d67062f53fd3/test/test_kunlun_partial_kv_commit.py)。
