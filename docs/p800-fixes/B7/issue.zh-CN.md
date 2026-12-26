<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# bug: K/V 头宽为 128/96 时写入成功，但回读的 V 内容错误

## Bug Description · 问题描述

**优先级 P0** · 复测基线 [`6b45561`](https://github.com/QIW9/sglang-kunlun/commit/6b45561853e4d140640b159d0393c95716668d1e) · [`sglang_kunlun/hooks/mem_cache/kunlun_pools.py`](https://github.com/QIW9/sglang-kunlun/blob/6b45561853e4d140640b159d0393c95716668d1e/sglang_kunlun/hooks/mem_cache/kunlun_pools.py)

在四头 FP16 缓存中跨页写入 7 个槽位，算子正常返回。逐头回读时 K 与输入完全一致，V 的有效区域已经变化。只检查服务能否启动或张量形状，无法发现这一静默错误。

## Steps to Reproduce · 复现步骤

用于隔离其他故障的复现基线为 [`fix/kunlun-paged-kv-layout`](https://github.com/QIW9/sglang-kunlun/tree/48eea544d7a12d82e0cea78066994c4c489b9974)。

在已注册插件的 P800 环境中检出 main。使用不同的 token 和头数据，避免常量输入掩盖偏移错误。

```python
import torch
from sglang.srt.plugins import load_plugins

load_plugins()
from types import SimpleNamespace
from sglang_kunlun.hooks.mem_cache.kunlun_pools import KunlunMHATokenToKVPool

pool = KunlunMHATokenToKVPool(
    512, 128, torch.float16, 4, 128, 2, "cuda", False,
    v_head_dim=96, enable_alt_stream=False,
)
slots = torch.tensor([128, 255, 256, 398, 511, 607, 639], device="cuda")

def pattern(d):
    return torch.arange(7 * 4 * d).reshape(7, 4, d).remainder(997).half().cuda()

k, v = pattern(128), -pattern(96)
pool.set_kv_buffer(SimpleNamespace(layer_id=0), slots, k, v)
keys, values = pool.get_kv_buffer(0)
kr = keys[slots // 128, :, slots % 128]
vr = values[slots // 128, :, slots % 128]
print(torch.equal(kr, k), torch.equal(vr[..., :96], v))
assert torch.equal(vr[..., :96], v)
assert not vr[..., 96:].any()
```

原版打印 `True False`，随后第一个断言失败。对照组把 V 的宽度和切片一起改为 64，K 和 V 均正确。也可在 B2 的分页分支复现同一问题。

## Expected Behavior · 预期行为

每个槽位每个头的前 96 个 V 元素应与输入逐值相等，尾部 32 个元素应为零。已补齐到物理宽度的 V 应直接写入。无法匹配物理布局的形状应在调用算子前被拒绝。

## Additional Context · 补充信息

缓存每个头的物理宽度是 128。原逻辑只要发现声明的 K/V 宽度不同就固定补 64，96 会变成 160，写入算子却按 128 读取。128/64 与 192/128 两组恰好都差 64，因此无法捕获此缺陷。

按每个头的内容核对，不能只检查张量形状或算子返回值。

TencentOS Server 3.2，双卡 P800 OAM，驱动 5.0.21.43。Python 3.10.22，SGLang 0.5.14，PyTorch 2.9.0+cu128 经 torch_xmlir 适配，kunlun_ops 0.1.204，xspeedgate_ops 1.4.0，XCCL 3.1.8.1。

对应的回归测试见 [`test/test_kunlun_value_padding.py`](https://github.com/QIW9/sglang-kunlun/blob/0f3b2a8656ab332355f7a6eb5281f44721a447cb/test/test_kunlun_value_padding.py)。
