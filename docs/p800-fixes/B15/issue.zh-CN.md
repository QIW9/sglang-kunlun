<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# bug: 关闭归一化后分组路由仍把权重除以行和

## Bug Description · 问题描述

**优先级 P0** · 复测基线 [`6b45561`](https://github.com/QIW9/sglang-kunlun/commit/6b45561853e4d140640b159d0393c95716668d1e) · [`sglang_kunlun/kernels/kernel_ops.py`](https://github.com/QIW9/sglang-kunlun/blob/6b45561853e4d140640b159d0393c95716668d1e/sglang_kunlun/kernels/kernel_ops.py)

`grouped_topk` 忽略 `renormalize=False`。选择的专家编号正确，但实际权重经过归一化，改变了各专家对输出的贡献。在一组固定输入中，每个权重应为 0.75，实际只有 0.375，整个调用没有报错。

## Steps to Reproduce · 复现步骤

运行以下最小算例。两行都是 128 个零 logits，只用偏置打破部分并列。保留 4 个专家，缩放系数为 1.5。

```python
import torch
from sglang.srt.plugins import load_plugins

load_plugins()
from sglang.jit_kernel.grouped_topk import grouped_topk

x = torch.zeros(2, 128, device="cuda")
b = torch.full((128,), -2.0, device="cuda")
b[1] = -0.2
for normalize in (False, True):
    w, ids = grouped_topk(x, b, 1, 1, 4, normalize, 1.5)
    print(normalize, ids[0].tolist(), w[0].tolist())
```

## Expected Behavior · 预期行为

两种模式均返回 `[1, 0, 2, 3]`。每个原始 sigmoid 分数为 0.5。禁用归一化时每项应为 `0.5 × 1.5 = 0.75`，开启时每项应为 `0.5 / 2 × 1.5 = 0.375`。

## Additional Context · 补充信息

从 JIT 兼容接口和 SGLang 的 `biased_grouped_topk_gpu` 入口分别检查。在随机 64、128 和 256 专家输入上也观察到权重差异。

只比较专家编号会漏报。应在相同输入和编号下单独核对权重，并保留归一化开启时的对照组。

TencentOS Server 3.2，双卡 P800 OAM，驱动 5.0.21.43。Python 3.10.22，SGLang 0.5.14，PyTorch 2.9.0+cu128 经 torch_xmlir 适配，kunlun_ops 0.1.204，xspeedgate_ops 1.4.0，XCCL 3.1.8.1。

对应的回归测试见 [`test/test_kunlun_grouped_weights.py`](https://github.com/QIW9/sglang-kunlun/blob/9649bfa73f7d7461b1a8e1d9c5f8c60c3f92eb63/test/test_kunlun_grouped_weights.py)。
