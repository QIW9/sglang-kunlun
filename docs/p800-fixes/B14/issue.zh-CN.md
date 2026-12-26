<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# bug: 分组门控调用昆仑算子时传入错误的统计缓冲区参数

## Bug Description · 问题描述

**优先级 P1** · 复测基线 [`6b45561`](https://github.com/QIW9/sglang-kunlun/commit/6b45561853e4d140640b159d0393c95716668d1e) · [`sglang_kunlun/kernels/sgl_kernel_kunlun/top_k.py`](https://github.com/QIW9/sglang-kunlun/blob/6b45561853e4d140640b159d0393c95716668d1e/sglang_kunlun/kernels/sgl_kernel_kunlun/top_k.py)

`sgl_kernel.moe_fused_gate` 将统计张量命名为 `block_static`。当前运行时要求 `block_statistic`，调用时抛出 `TypeError`，无法写回专家编号和门控权重。另一种触发方式是输入零行，原实现仍会尝试启动内核。

## Steps to Reproduce · 复现步骤

配置插件和昆仑运行时后执行以下代码。用固定种子构造 4 个 token、256 个专家和校正偏置，从 8 组中选出 4 组，再返回 8 个专家。

```python
import torch
from sglang.srt.plugins import load_plugins

load_plugins()
from sgl_kernel import moe_fused_gate

g = torch.Generator().manual_seed(131)
x = torch.randn(4, 256, generator=g).cuda()
b = (torch.randn(256, generator=g) * 0.25).cuda()
w, ids = moe_fused_gate(x, b, 8, 4, 8, 0, 1.5, True)
print(w.sum(1).cpu(), ids.shape)
```

将最后一个参数设为 False，再用 `x[:0]` 分别复测。

## Expected Behavior · 预期行为

正常批次返回形状为 `[4, 8]` 的 FP32 权重和 INT32 编号。开启输出缩放时每行权重之和为 1.5，关闭时为 1。空输入直接返回两个形状为 `[0, 8]` 的张量。

## Additional Context · 补充信息

在支持该接口的运行时可以用 `help(kunlun_ops.moe_sigmoid_group_topk_norm)` 核实关键字。使用不含共享专家的配置能单独复现参数问题。

偏置参与专家排名。比较时按专家编号配对权重，避免把同一组专家的返回顺序差异误当成数值错误。

TencentOS Server 3.2，双卡 P800 OAM，驱动 5.0.21.43。Python 3.10.22，SGLang 0.5.14，PyTorch 2.9.0+cu128 经 torch_xmlir 适配，kunlun_ops 0.1.204，xspeedgate_ops 1.4.0，XCCL 3.1.8.1。

对应的回归测试见 [`test/test_kunlun_moe_gate.py`](https://github.com/QIW9/sglang-kunlun/blob/2f4322f8f22d2c36f44462f96db873085a6eb852/test/test_kunlun_moe_gate.py)。
