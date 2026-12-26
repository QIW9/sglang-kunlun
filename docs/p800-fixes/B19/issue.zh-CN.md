<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# bug: Kimi K2 路由进入未实现的专用门控接口

## Bug Description · 问题描述

**优先级 P1** · 复测基线 [`6b45561`](https://github.com/QIW9/sglang-kunlun/commit/6b45561853e4d140640b159d0393c95716668d1e) · [`sglang_kunlun/bootstrap/sgl_kernel_stub.py`](https://github.com/QIW9/sglang-kunlun/blob/6b45561853e4d140640b159d0393c95716668d1e/sglang_kunlun/bootstrap/sgl_kernel_stub.py)

当专家数为 384、专家组数为 1 时，SGLang 调用 `sgl_kernel.kimi_k2_moe_fused_gate`。插件中的占位函数抛出 `NotImplementedError`，尽管本地算子库提供了对应内核。

## Steps to Reproduce · 复现步骤

用于隔离其他故障的复现基线为 [`fix/kunlun-moe-topk-stubs`](https://github.com/QIW9/sglang-kunlun/tree/762f7835dae2d895403915a7eeafd97235238c49)。

构造 4×384 的随机 FP32 logits 和校正偏置，固定种子为 53。用单组、top-k 为 8、缩放为 1.5 的配置调用，再切换至 top-k 为 4 并关闭归一化。

```python
import torch
from sglang.srt.plugins import load_plugins

load_plugins()
from sglang.srt.layers.moe.topk import TopKConfig, select_experts

g = torch.Generator().manual_seed(53)
x = torch.randn(4, 384, generator=g).cuda()
bias = (torch.randn(384, generator=g) * 0.25).cuda()
cfg = TopKConfig(
    top_k=8, use_grouped_topk=True, num_expert_group=1,
    topk_group=1, correction_bias=bias, renormalize=True,
    scoring_func="sigmoid", routed_scaling_factor=1.5,
    apply_routed_scaling_factor_on_output=True,
)
r = select_experts(x, x, cfg)
print(r.topk_ids.shape, r.topk_weights.sum(1).cpu())
```

## Expected Behavior · 预期行为

按 sigmoid 和偏置之和选择专家，再读取未加偏置的 sigmoid 权重。该专用接口在开启归一化且请求输出缩放时应用系数。关闭归一化时保留原始权重。缺省系数按 1 处理。

## Additional Context · 补充信息

专用算子的缩放约定和 B15 的通用分组接口不同。比较基准要分别覆盖归一化开关、缩放开关与缺省值。

384 专家且只有一个组时会进入专用分支。多组的通用门控测试不能覆盖该入口。

TencentOS Server 3.2，双卡 P800 OAM，驱动 5.0.21.43。Python 3.10.22，SGLang 0.5.14，PyTorch 2.9.0+cu128 经 torch_xmlir 适配，kunlun_ops 0.1.204，xspeedgate_ops 1.4.0，XCCL 3.1.8.1。

对应的回归测试见 [`test/test_kunlun_kimi_gate.py`](https://github.com/QIW9/sglang-kunlun/blob/c9fde2227c5d804ba3394060e0421a637d3164a6/test/test_kunlun_kimi_gate.py)。
