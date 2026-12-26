<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# bug: 启用分页 KV 复制后 MHA 池在 Triton 预热时抛出异常

## Bug Description · 问题描述

**优先级 P1** · 复测基线 [`6b45561`](https://github.com/QIW9/sglang-kunlun/commit/6b45561853e4d140640b159d0393c95716668d1e) · [`sglang_kunlun/hooks/mem_cache/kunlun_pools.py`](https://github.com/QIW9/sglang-kunlun/blob/6b45561853e4d140640b159d0393c95716668d1e/sglang_kunlun/hooks/mem_cache/kunlun_pools.py)

设置 `enable_kv_cache_copy=True` 后，创建 Kunlun MHA 池就会报 `RuntimeError: 0 compatible backends for target (cuda)`。V 头宽为 64 和 128 时均可复现。依赖该接口的调用方无法进入后续复制步骤。

## Steps to Reproduce · 复现步骤

用于隔离其他故障的复现基线为 [`fix/kunlun-paged-kv-layout`](https://github.com/QIW9/sglang-kunlun/tree/48eea544d7a12d82e0cea78066994c4c489b9974)。

用 main 的异维缓存复现，或检出 B2 的 `fix/kunlun-paged-kv-layout` 排除等维布局的干扰。在 P800 上运行下方代码。原实现会停在构造函数，修复后可继续校验跨页移动。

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

将 `v_head_dim` 设为 128 复跑，并以关闭复制开关的池构造为对照。

## Expected Behavior · 预期行为

启用缓存移动后应能构造池。调用 `move_kv_cache(tgt_loc, src_loc)` 时，即使源和目标部分重叠或多处读取同一源，也要保留复制前的所有源值。空操作不改变缓存。

## Additional Context · 补充信息

父类预热的 Triton 实现以 token 为连续行。昆仑缓存的物理轴顺序是页、头、页内偏移、头宽。即使跳过预热，沿第一维直接用 token 槽号取行也无法正确定位。

缓存按页和头排列，相邻 token 跨多个头并不组成连续的内存行。

TencentOS Server 3.2，双卡 P800 OAM，驱动 5.0.21.43。Python 3.10.22，SGLang 0.5.14，PyTorch 2.9.0+cu128 经 torch_xmlir 适配，kunlun_ops 0.1.204，xspeedgate_ops 1.4.0，XCCL 3.1.8.1。

对应的回归测试见 [`test/test_kunlun_paged_kv.py`](https://github.com/QIW9/sglang-kunlun/blob/7d63795b7e41039c510d88f48eb5c388ee2f4fb2/test/test_kunlun_paged_kv.py)。
