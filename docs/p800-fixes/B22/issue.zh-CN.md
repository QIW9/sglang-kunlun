<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# bug: 传入 expert_ids 时昆仑 SiLU 门控直接触发断言

## Bug Description · 问题描述

**优先级 P1** · 对照基线 [`9649bfa`](https://github.com/QIW9/sglang-kunlun/commit/9649bfa73f7d7461b1a8e1d9c5f8c60c3f92eb63) · [`sglang_kunlun/kernels/kernel_ops.py`](https://github.com/QIW9/sglang-kunlun/blob/f483784ab175e40e397673edc07106c2641f8410/sglang_kunlun/kernels/kernel_ops.py)

调用 `silu_and_mul` 时，如果 MoE 为每个 token 或每个块传入专家编号，原实现会触发不支持过滤的断言，无法完成门控计算。

## Steps to Reproduce · 复现步骤

用于隔离其他故障的复现基线为 [`fix/kunlun-moe-route-weights`](https://github.com/QIW9/sglang-kunlun/tree/9649bfa73f7d7461b1a8e1d9c5f8c60c3f92eb63)。

在独立的干净工作区检出基线，仅取回修复分支的新增测试。确保插件从该工作区加载，使用已安装昆仑运行时的 Python 环境。

```bash
git fetch origin fix/kunlun-moe-route-weights fix/kunlun-moe-filtered-swiglu
git switch --detach origin/fix/kunlun-moe-route-weights
git show origin/fix/kunlun-moe-filtered-swiglu:test/test_kunlun_filtered_swiglu.py > test/test_kunlun_filtered_swiglu.py
python -m pytest -q test/test_kunlun_filtered_swiglu.py
```

用 5 行输入，将输出预填为 -123。取 expert_step=2、expert_ids=[-1, 4, -1]。再用步长 1 和 8 覆盖逐行与全部跳过的情况。

## Expected Behavior · 预期行为

只有第 3、4 行更新为 SiLU(gate) 乘以 up。其余行和尾块保留调用方原值。无过滤时继续使用融合算子。

## Additional Context · 补充信息

专家 -1 表示跳过。测试同时检查返回对象与原输出为同一张量，并逐元素检查保留值。

专家 -1 表示跳过。测试同时检查返回对象与原输出为同一张量，并逐元素检查保留值。

TencentOS Server 3.2，双卡 P800 OAM，驱动 5.0.21.43。Python 3.10.22，SGLang 0.5.14，PyTorch 2.9.0+cu128 经 torch_xmlir 适配，kunlun_ops 0.1.204，xspeedgate_ops 1.4.0，XCCL 3.1.8.1。

对应的回归测试见 [`test/test_kunlun_filtered_swiglu.py`](https://github.com/QIW9/sglang-kunlun/blob/f483784ab175e40e397673edc07106c2641f8410/test/test_kunlun_filtered_swiglu.py)。
