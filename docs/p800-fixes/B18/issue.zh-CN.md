<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# bug: 分组路由在昆仑设备上进入不兼容的 FlashInfer 后端

## Bug Description · 问题描述

**优先级 P1** · 复测基线 [`6b45561`](https://github.com/QIW9/sglang-kunlun/commit/6b45561853e4d140640b159d0393c95716668d1e) · [`sglang_kunlun/hooks/layers/moe/topk.py`](https://github.com/QIW9/sglang-kunlun/blob/6b45561853e4d140640b159d0393c95716668d1e/sglang_kunlun/hooks/layers/moe/topk.py)

上层 `select_experts` 处理带偏置的多组、单专家或融合共享专家配置时，仍可能进入 FlashInfer。实测抛出 `BackendSupportedError`，提示 `fused_topk_deepseek does not support compute capability 80`。仅关闭 FlashInfer 环境开关没有阻止该分发。

## Steps to Reproduce · 复现步骤

用于隔离其他故障的复现基线为 [`fix/kunlun-moe-route-weights`](https://github.com/QIW9/sglang-kunlun/tree/9649bfa73f7d7461b1a8e1d9c5f8c60c3f92eb63)。

使用 256 个专家，每 32 个一组，保留得分最高的 4 组。设定偏置、归一化和输出缩放，通过模型实际使用的接口调用。

```python
import torch
from sglang.srt.plugins import load_plugins

load_plugins()
from sglang.srt.layers.moe.topk import TopKConfig, select_experts

g = torch.Generator().manual_seed(53)
x = torch.randn(4, 256, generator=g).cuda()
bias = (torch.randn(256, generator=g) * 0.25).cuda()
cfg = TopKConfig(
    top_k=8, use_grouped_topk=True, num_expert_group=8,
    topk_group=4, correction_bias=bias, renormalize=True,
    scoring_func="sigmoid", routed_scaling_factor=1.5,
    apply_routed_scaling_factor_on_output=True,
)
r = select_experts(x, x, cfg)
print(r.topk_ids.shape, r.topk_weights.sum(1).cpu())
```

将 `num_fused_shared_experts` 改为 1 或 2，同时把总 top-k 增至 9 或 10，保持路由专家数为 8。

## Expected Behavior · 预期行为

选择的路由专家应来自得分最高的组。归一化并应用缩放后，路由部分每行权重之和应为 1.5。共享专家按顺序占用附加列，逻辑编号从 256 开始。

## Additional Context · 补充信息

基线 B15 已修正关闭归一化时的权重。该复现同时验证能否从上层调到此实现，以及多组打分、输出缩放和共享槽位是否正确。

通过 select_experts 进入上游分发逻辑。直接调用底层算子会跳过出错的后端选择。

TencentOS Server 3.2，双卡 P800 OAM，驱动 5.0.21.43。Python 3.10.22，SGLang 0.5.14，PyTorch 2.9.0+cu128 经 torch_xmlir 适配，kunlun_ops 0.1.204，xspeedgate_ops 1.4.0，XCCL 3.1.8.1。

对应的回归测试见 [`test/test_kunlun_grouped_backend.py`](https://github.com/QIW9/sglang-kunlun/blob/0bdfbd696cd0c7671103ba1b084348ee5d142809/test/test_kunlun_grouped_backend.py)。
