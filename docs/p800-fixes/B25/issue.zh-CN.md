<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# bug: 直接导入 sgl_kernel 的激活函数会在调用时抛出异常

## Bug Description · 问题描述

**优先级 P1** · 对照基线 [`10c6a5b`](https://github.com/QIW9/sglang-kunlun/commit/10c6a5be2c6f336c9b7d8e087da1620fa530b2f3) · [`sglang_kunlun/bootstrap/sgl_kernel_stub.py`](https://github.com/QIW9/sglang-kunlun/blob/48e36458a976ad3895748a6d138fce9fc1cb52ce/sglang_kunlun/bootstrap/sgl_kernel_stub.py)

B23 已覆盖 JIT 路径。直接从 `sgl_kernel` 或 `sgl_kernel.elementwise` 取出的三个符号仍是占位对象。导入成功后第一次调用即抛出 NotImplementedError。

## Steps to Reproduce · 复现步骤

用于隔离其他故障的复现基线为 [`fix/kunlun-gelu-relu-activations`](https://github.com/QIW9/sglang-kunlun/tree/10c6a5be2c6f336c9b7d8e087da1620fa530b2f3)。

在独立的干净工作区检出基线，仅取回修复分支的新增测试。确保插件从该工作区加载，使用已安装昆仑运行时的 Python 环境。

```bash
git fetch origin fix/kunlun-gelu-relu-activations fix/kunlun-sgl-kernel-activation-exports
git switch --detach origin/fix/kunlun-gelu-relu-activations
git show origin/fix/kunlun-sgl-kernel-activation-exports:test/test_kunlun_activation_exports.py > test/test_kunlun_activation_exports.py
python -m pytest -q test/test_kunlun_activation_exports.py
```

在插件加载后，分别从两个模块取得 gelu_and_mul、gelu_tanh_and_mul 和 relu2，传入形状为 [3, 256] 的 FP16 输入。对比预分配与自动分配输出。

## Expected Behavior · 预期行为

六个入口都应返回与 FP32 参考转换后相符的值，保留输入，并在传入输出时返回同一张量。

## Additional Context · 补充信息

SGLang 0.5.14 的 XPU 激活分支直接导入两种门控 GELU。平方 ReLU 作为直接兼容调用单独验证。

SGLang 0.5.14 的 XPU 激活分支直接导入两种门控 GELU。平方 ReLU 作为直接兼容调用单独验证。

TencentOS Server 3.2，双卡 P800 OAM，驱动 5.0.21.43。Python 3.10.22，SGLang 0.5.14，PyTorch 2.9.0+cu128 经 torch_xmlir 适配，kunlun_ops 0.1.204，xspeedgate_ops 1.4.0，XCCL 3.1.8.1。

对应的回归测试见 [`test/test_kunlun_activation_exports.py`](https://github.com/QIW9/sglang-kunlun/blob/48e36458a976ad3895748a6d138fce9fc1cb52ce/test/test_kunlun_activation_exports.py)。
