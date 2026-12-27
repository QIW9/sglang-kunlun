<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# bug: 昆仑的两个 sgl_kernel 入口调用 Gemma RMSNorm 时抛出 NotImplementedError

## Bug Description · 问题描述

**优先级 P1** · 复测基线 [`48e3645`](https://github.com/QIW9/sglang-kunlun/commit/48e36458a976ad3895748a6d138fce9fc1cb52ce) · [`sglang_kunlun/bootstrap/sgl_kernel_stub.py`](https://github.com/QIW9/sglang-kunlun/blob/48e36458a976ad3895748a6d138fce9fc1cb52ce/sglang_kunlun/bootstrap/sgl_kernel_stub.py)

在 P800 上预热缩小层数和专家数的 Qwen3-Next 配置时，第一处 Gemma 归一化调用抛出 `NotImplementedError`。插件只绑定了普通 RMSNorm。分别调用 `sgl_kernel` 和 `sgl_kernel.elementwise` 发现，两条路径中的 `gemma_rmsnorm` 和 `gemma_fused_add_rmsnorm` 都落入了占位实现。

## Steps to Reproduce · 复现步骤

用于隔离其他故障的复现基线为 [`fix/kunlun-sgl-kernel-activation-exports`](https://github.com/QIW9/sglang-kunlun/tree/48e36458a976ad3895748a6d138fce9fc1cb52ce)。

在干净的临时工作区中使用已配置昆仑运行时的 Python，确保插件从该工作区导入。以下命令假设 origin 指向此 fork，检出基线后只复制回归测试。

```bash
git fetch origin fix/kunlun-sgl-kernel-activation-exports fix/kunlun-gemma-rmsnorm
git switch --detach origin/fix/kunlun-sgl-kernel-activation-exports
git show origin/fix/kunlun-gemma-rmsnorm:test/test_kunlun_gemma_norm.py > test/test_kunlun_gemma_norm.py
python -m pytest -q test/test_kunlun_gemma_norm.py
```

用固定随机种子 770 构造两组 4 × 2048 张量，缩放参数从 −1 线性递增至 1，epsilon 设为 1e-5。切换 FP16 与 BF16，分别从两个模块调用普通版和残差版。基线上 8 组调用全部失败。

## Expected Behavior · 预期行为

普通版返回单独的输出并保留输入。残差版将归一化前的和写入 residual，将归一化结果写入 x，返回 None。两版都应使用 1 + weight 作为缩放因子并保持 weight 原值。

## Additional Context · 补充信息

两条导入路径都可成功加载模块。只有实际调用函数才会暴露缺失的绑定。使用缩小配置和占位权重可以复现启动阶段的调用，不需要下载完整模型。

Gemma 的权重相对 1 表示偏移量。直接复用普通 RMSNorm 的缩放规则会改变输出，残差路径还需保留后续层将要读取的加法结果。

TencentOS Server 3.2，双卡 P800 OAM，驱动 5.0.21.43。Python 3.10.22，SGLang 0.5.14，PyTorch 2.9.0+cu128 经 torch_xmlir 适配，kunlun_ops 0.1.204，xspeedgate_ops 1.4.0，XCCL 3.1.8.1。

对应的回归测试见 [`test/test_kunlun_gemma_norm.py`](https://github.com/QIW9/sglang-kunlun/blob/130355d134d3c6e70d11b1388fa257a876ca4ed2/test/test_kunlun_gemma_norm.py)。
