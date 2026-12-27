<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# bug: 推测解码分配草稿位置后 INT64 输出仍保留旧值

## Bug Description · 问题描述

**优先级 P1** · 对照基线 [`9649bfa`](https://github.com/QIW9/sglang-kunlun/commit/9649bfa73f7d7461b1a8e1d9c5f8c60c3f92eb63) · [`sglang_kunlun/kernels/kernel_ops.py`](https://github.com/QIW9/sglang-kunlun/blob/681d4cebe70db7bae2e98a7d9d77b40e62c65e47/sglang_kunlun/kernels/kernel_ops.py)

EAGLE 使用 INT64 的 `out_cache_loc`。昆仑算子原地写入 INT32 张量，原实现传入临时转换结果后直接丢弃。调用正常返回，但后续读取的仍是原来的槽位值。

## Steps to Reproduce · 复现步骤

用于隔离其他故障的复现基线为 [`fix/kunlun-moe-route-weights`](https://github.com/QIW9/sglang-kunlun/tree/9649bfa73f7d7461b1a8e1d9c5f8c60c3f92eb63)。

在独立的干净工作区检出基线，仅取回修复分支的新增测试。确保插件从该工作区加载，使用已安装昆仑运行时的 Python 环境。

```bash
git fetch origin fix/kunlun-moe-route-weights fix/kunlun-draft-cache-locations
git switch --detach origin/fix/kunlun-moe-route-weights
git show origin/fix/kunlun-draft-cache-locations:test/test_kunlun_draft_cache_locs.py > test/test_kunlun_draft_cache_locs.py
python -m pytest -q test/test_kunlun_draft_cache_locs.py
```

用宽度 8 的表和请求顺序 [1, 0] 运行两步草稿分配。先把输出填成 -1，再分别测试 INT32 和 INT64。设备用例还会交换三行请求的顺序，并改变 top-k 和步数。

## Expected Behavior · 预期行为

模拟算子写入 [9, 10, 3, 4] 后，调用方应直接读到这四个位置。两种输出类型应按请求顺序给出相同位置。

## Additional Context · 补充信息

可用 CPU 模拟用例隔离写回问题，设备用例通过 SGLang 的 `assign_draft_cache_locs_contiguous` 入口调用。

可用 CPU 模拟用例隔离写回问题，设备用例通过 SGLang 的 `assign_draft_cache_locs_contiguous` 入口调用。

TencentOS Server 3.2，双卡 P800 OAM，驱动 5.0.21.43。Python 3.10.22，SGLang 0.5.14，PyTorch 2.9.0+cu128 经 torch_xmlir 适配，kunlun_ops 0.1.204，xspeedgate_ops 1.4.0，XCCL 3.1.8.1。

对应的回归测试见 [`test/test_kunlun_draft_cache_locs.py`](https://github.com/QIW9/sglang-kunlun/blob/681d4cebe70db7bae2e98a7d9d77b40e62c65e47/test/test_kunlun_draft_cache_locs.py)。
