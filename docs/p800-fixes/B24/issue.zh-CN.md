<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# bug: 昆仑 MHA 忽略层指定的非默认缩放系数

## Bug Description · 问题描述

**优先级 P1** · 对照基线 [`9557b94`](https://github.com/QIW9/sglang-kunlun/commit/9557b94446119a8316a4442588ca0852ca18a91a) · [`sglang_kunlun/hooks/layers/attention/kunlun_backend.py`](https://github.com/QIW9/sglang-kunlun/blob/912926057334968e457f52c61aad50a130ed62af/sglang_kunlun/hooks/layers/attention/kunlun_backend.py)

当 layer.scaling 不等于头维度平方根的倒数时，昆仑 MHA 仍按默认系数计算。形状和返回类型正常，注意力分布却发生变化。

## Steps to Reproduce · 复现步骤

用于隔离其他故障的复现基线为 [`fix/kunlun-mixed-batch-metadata`](https://github.com/QIW9/sglang-kunlun/tree/9557b94446119a8316a4442588ca0852ca18a91a)。

在独立的干净工作区检出基线，仅取回修复分支的新增测试。确保插件从该工作区加载，使用已安装昆仑运行时的 Python 环境。

```bash
git fetch origin fix/kunlun-mixed-batch-metadata fix/kunlun-attention-scale
git switch --detach origin/fix/kunlun-mixed-batch-metadata
git show origin/fix/kunlun-attention-scale:test/test_kunlun_attention_scale.py > test/test_kunlun_attention_scale.py
python -m pytest -q test/test_kunlun_attention_scale.py
```

取 4 个头，头维度和页大小均为 128。最后一条查询的两个点积为 [0, 8]，V 分别为 0、1。先用默认系数，再改为 0.25。分别测试直接预填充、分页预填充、解码、目标验证和草稿扩展。

## Expected Behavior · 预期行为

最后一条查询的每个分量都应等于 sigmoid(8 × scale)。当系数为 0.25 时约为 0.8808，默认系数时约为 0.6698。Q 保持不变。

## Additional Context · 补充信息

预填充算子的 alpha 乘在内置系数上。直接传绝对系数会使它被缩放两次。

预填充算子的 alpha 乘在内置系数上。直接传绝对系数会使它被缩放两次。

TencentOS Server 3.2，双卡 P800 OAM，驱动 5.0.21.43。Python 3.10.22，SGLang 0.5.14，PyTorch 2.9.0+cu128 经 torch_xmlir 适配，kunlun_ops 0.1.204，xspeedgate_ops 1.4.0，XCCL 3.1.8.1。

对应的回归测试见 [`test/test_kunlun_attention_scale.py`](https://github.com/QIW9/sglang-kunlun/blob/912926057334968e457f52c61aad50a130ed62af/test/test_kunlun_attention_scale.py)。
