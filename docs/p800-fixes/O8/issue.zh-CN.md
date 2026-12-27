<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# feature: 为双卡 FP16 Qwen3 提供可选的融合算子

## Feature Description · 功能描述

**优先级 P2** · 对照基线 [`c63ca66`](https://github.com/QIW9/sglang-kunlun/commit/c63ca664e4bf7d3c26849a24874c94abe7724b86) · [`sglang_kunlun/hooks/models/qwen3.py`](https://github.com/QIW9/sglang-kunlun/blob/04d616ef6a40a75fc82925f6a5c2d742fb09954d/sglang_kunlun/hooks/models/qwen3.py)

仅为支持的非量化模型调用 split_norm_rope_neox2。默认关闭，布局不兼容时走原生路径。核对 Q/K 数值、V 原值及生成序列。

## Motivation / Use Case · 使用场景与动机

Qwen3 的 QKV 投影后需要拆分、两次 RMSNorm 与旋转编码。逐层调度这些操作增加小批次解码开销。直接传入二维 RoPE 缓存也不符合昆仑融合算子的布局要求。

优化分支的对照基线为 [`integration/p800-core`](https://github.com/QIW9/sglang-kunlun/tree/c63ca664e4bf7d3c26849a24874c94abe7724b86)。

在已配置插件和运行时的干净工作区运行分支回归。

```bash
git fetch origin integration/p800-core perf/kunlun-qwen3-fused-rope
git switch --detach origin/perf/kunlun-qwen3-fused-rope
python -m pytest -q test/test_kunlun_qwen3_fusion.py
```

在优化集成分支上分两次启动 Qwen3-0.6B，分别在启动前设置 `SGLANG_KUNLUN_QWEN3_FUSED_ROPE=0` 和 `=1`。使用 TP2、FP16、页大小 128、预填充分块 8192、解码图上限 16，关闭 Radix 与 overlap。检查两卡打包日志，再按相同请求顺序运行。

## Additional Context · 补充信息

40,960 个位置的打包表额外占 40 MiB。单组短测不能推断其他模型或并发下的收益。

40,960 个位置的打包表额外占 40 MiB。单组短测不能推断其他模型或并发下的收益。

TencentOS Server 3.2，双卡 P800 OAM，驱动 5.0.21.43。Python 3.10.22，SGLang 0.5.14，PyTorch 2.9.0+cu128 经 torch_xmlir 适配，kunlun_ops 0.1.204，xspeedgate_ops 1.4.0，XCCL 3.1.8.1。

对应的回归测试见 [`test/test_kunlun_qwen3_fusion.py`](https://github.com/QIW9/sglang-kunlun/blob/04d616ef6a40a75fc82925f6a5c2d742fb09954d/test/test_kunlun_qwen3_fusion.py)。
