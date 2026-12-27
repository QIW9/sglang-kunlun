<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# bug: 起始层号非零时，MLA 缓存写入会选错缓冲区或越界

## Bug Description · 问题描述

**优先级 P0** · 复测基线 [`0031e48`](https://github.com/QIW9/sglang-kunlun/commit/0031e48cc00f9e773b3c3bea2a4d89d976d4f434) · [`sglang_kunlun/hooks/mem_cache/kunlun_pools.py`](https://github.com/QIW9/sglang-kunlun/blob/0031e48cc00f9e773b3c3bea2a4d89d976d4f434/sglang_kunlun/hooks/mem_cache/kunlun_pools.py)

普通 MLA 池在每个流水线阶段只分配本地层的缓存。读取时 SGLang 会扣除 start_layer，但昆仑写入时直接用全局层号索引本地列表。一个只管理全局第 1、2 层的池写入第 1 层时，算子拿到第 2 层的缓冲区，调用正常返回。写入第 2 层时则触发 `IndexError: list index out of range`。

## Steps to Reproduce · 复现步骤

用于隔离其他故障的复现基线为 [`fix/kunlun-mla-pool-init`](https://github.com/QIW9/sglang-kunlun/tree/0031e48cc00f9e773b3c3bea2a4d89d976d4f434)。

在干净的临时工作区中使用已配置昆仑运行时的 Python，确保插件从该工作区导入。以下命令假设 origin 指向此 fork，检出基线后只复制回归测试。

```bash
git fetch origin fix/kunlun-mla-pool-init fix/kunlun-mla-local-layer
git switch --detach origin/fix/kunlun-mla-pool-init
git show origin/fix/kunlun-mla-local-layer:test/test_kunlun_mla_init.py > test/test_kunlun_mla_init.py
python -m pytest -q test/test_kunlun_mla_init.py
```

在测试文件中用 `-k "local_write_target or sharded_layer_writes"` 可单独运行新增的 7 个用例。令 start_layer=1、end_layer=3，每次用新的两层池写一层，检查槽位 255、256、129 和所有未写入位置。用起始层为 0 的池作为对照。

## Expected Behavior · 预期行为

全局第 1、2 层的写入应分别落到本地缓冲区 0、1。读回的内容应与输入的 512 维非旋转部分和 64 维旋转部分按序拼接的结果逐值一致，所有其他槽位和另一层都应保持不变。

## Additional Context · 补充信息

只测从第 0 层开始的池无法触发这个差异。只检查调用能否返回也会漏掉第一层写进相邻缓冲区的情况。无需完整模型就能核对算子收到的物理缓冲区。

槽位属于 token 维度。即使所有槽位均合法，错误的层号仍会让后续读取看到旧值。

TencentOS Server 3.2，双卡 P800 OAM，驱动 5.0.21.43。Python 3.10.22，SGLang 0.5.14，PyTorch 2.9.0+cu128 经 torch_xmlir 适配，kunlun_ops 0.1.204，xspeedgate_ops 1.4.0，XCCL 3.1.8.1。

对应的回归测试见 [`test/test_kunlun_mla_init.py`](https://github.com/QIW9/sglang-kunlun/blob/d50d0753f9282c536436d4c6db15c8bbb29db1e0/test/test_kunlun_mla_init.py)。
