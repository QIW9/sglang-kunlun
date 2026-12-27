<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# bug: GELU 门控和平方 ReLU 在昆仑上仍尝试编译 CUDA 内核

## Bug Description · 问题描述

**优先级 P1** · 对照基线 [`f483784`](https://github.com/QIW9/sglang-kunlun/commit/f483784ab175e40e397673edc07106c2641f8410) · [`sglang_kunlun/kernels/kernel_ops.py`](https://github.com/QIW9/sglang-kunlun/blob/10c6a5be2c6f336c9b7d8e087da1620fa530b2f3/sglang_kunlun/kernels/kernel_ops.py)

插件已替换 SiLU，但 `sglang.jit_kernel.activation` 内另三个入口仍调用原 JIT。这个环境在第一次 GELU 调用时进入 CUDA 构建链，编译失败，激活层无法返回结果。

## Steps to Reproduce · 复现步骤

用于隔离其他故障的复现基线为 [`fix/kunlun-moe-filtered-swiglu`](https://github.com/QIW9/sglang-kunlun/tree/f483784ab175e40e397673edc07106c2641f8410)。

在独立的干净工作区检出基线，仅取回修复分支的新增测试。确保插件从该工作区加载，使用已安装昆仑运行时的 Python 环境。

```bash
git fetch origin fix/kunlun-moe-filtered-swiglu fix/kunlun-gelu-relu-activations
git switch --detach origin/fix/kunlun-moe-filtered-swiglu
git show origin/fix/kunlun-gelu-relu-activations:test/test_kunlun_gelu_relu.py > test/test_kunlun_gelu_relu.py
python -m pytest -q test/test_kunlun_gelu_relu.py
```

使用形状 [5, 256] 的 FP16 输入，分别调用精确 GELU、tanh 近似和平方 ReLU。再用三维与零行输入、BF16 和 FP32 重复。过滤测试使用步长 1 和 3。

## Expected Behavior · 预期行为

两种门控输出宽度应为 128，平方 ReLU 保持 256。结果应接近 FP32 参考转换到目标精度后的值，输入不变，传入的输出可原地复用。

## Additional Context · 补充信息

复查构建日志可见 nvcc 拒绝当前主机编译器。具体报错随工具链变化，检查是否进入了 CUDA 编译流程更容易定位原因。

复查构建日志可见 nvcc 拒绝当前主机编译器。具体报错随工具链变化，检查是否进入了 CUDA 编译流程更容易定位原因。

TencentOS Server 3.2，双卡 P800 OAM，驱动 5.0.21.43。Python 3.10.22，SGLang 0.5.14，PyTorch 2.9.0+cu128 经 torch_xmlir 适配，kunlun_ops 0.1.204，xspeedgate_ops 1.4.0，XCCL 3.1.8.1。

对应的回归测试见 [`test/test_kunlun_gelu_relu.py`](https://github.com/QIW9/sglang-kunlun/blob/10c6a5be2c6f336c9b7d8e087da1620fa530b2f3/test/test_kunlun_gelu_relu.py)。
