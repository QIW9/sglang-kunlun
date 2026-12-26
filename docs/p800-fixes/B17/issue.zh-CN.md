<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# bug: 非分组 MoE 预热时调用未实现的 topk_softmax 或 topk_sigmoid

## Bug Description · 问题描述

**优先级 P0** · 复测基线 [`6b45561`](https://github.com/QIW9/sglang-kunlun/commit/6b45561853e4d140640b159d0393c95716668d1e) · [`sglang_kunlun/bootstrap/sgl_kernel_stub.py`](https://github.com/QIW9/sglang-kunlun/blob/6b45561853e4d140640b159d0393c95716668d1e/sglang_kunlun/bootstrap/sgl_kernel_stub.py)

通过 `select_experts` 路由时，插件提供的 `sgl_kernel.topk_softmax` 和 `topk_sigmoid` 仍指向抛出 `NotImplementedError` 的占位函数。双卡随机小型 Qwen3MoE 服务在预热阶段的 softmax 选取处退出。

## Steps to Reproduce · 复现步骤

用于隔离其他故障的复现基线为 [`fix/kunlun-moe-gate-dispatch`](https://github.com/QIW9/sglang-kunlun/tree/2f4322f8f22d2c36f44462f96db873085a6eb852)。

用 FP32 固定 4 行、128 个专家、top-k 为 8。先跑 softmax，再将循环限制为 sigmoid 单独复现另一入口。

```python
import torch
from sglang.srt.plugins import load_plugins

load_plugins()
from sglang.srt.layers.moe.topk import TopKConfig, select_experts

g = torch.Generator().manual_seed(53)
x = torch.randn(4, 128, generator=g).cuda()
for scoring in ("softmax", "sigmoid"):
    cfg = TopKConfig(top_k=8, scoring_func=scoring, renormalize=True)
    r = select_experts(x, x, cfg)
    print(scoring, r.topk_ids.shape, r.topk_weights.sum(1).cpu())
```

服务验证还使用了随机初始化、2 层、隐藏维度 512、8 个专家、每个 token 激活 2 个专家的 FP16 Qwen3MoE，权重生成种子为 7801。

## Expected Behavior · 预期行为

两种评分均应返回 4×8 的 INT32 编号和 FP32 权重。开启归一化时每行权重之和约为 1。带校正偏置时只改变排名，权重仍来自原始分数。服务能完成预热并接受请求。

## Additional Context · 补充信息

模型只用于走通路由、张量并行和解码路径，随机输出不衡量语言能力。对照组已包含修复常规服务启动所需的 B1、B2、B3 和 B6。

这两个入口都要求原地填写调用方的权重和编号张量。只从 Python 函数返回新张量会让调用方继续读未初始化的缓冲区。

TencentOS Server 3.2，双卡 P800 OAM，驱动 5.0.21.43。Python 3.10.22，SGLang 0.5.14，PyTorch 2.9.0+cu128 经 torch_xmlir 适配，kunlun_ops 0.1.204，xspeedgate_ops 1.4.0，XCCL 3.1.8.1。

对应的回归测试见 [`test/test_kunlun_moe_topk.py`](https://github.com/QIW9/sglang-kunlun/blob/762f7835dae2d895403915a7eeafd97235238c49/test/test_kunlun_moe_topk.py)。
