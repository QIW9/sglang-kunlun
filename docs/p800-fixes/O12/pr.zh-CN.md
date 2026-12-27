<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# [Kernel][Attention] 一次展开请求偏移以生成 token 位置

## PR Description · 变更说明

[对应的 Issue 描述与复现步骤](https://github.com/QIW9/sglang-kunlun/blob/docs/p800-bugfixes/docs/p800-fixes/O12/issue.zh-CN.md) · [`f1bd816`](https://github.com/QIW9/sglang-kunlun/commit/f1bd816f790efcd914094c13f81e9224a0b59e64) · [`fix/kunlun-moe-route-weights...perf/kunlun-sequence-expansion`](https://github.com/QIW9/sglang-kunlun/compare/fix/kunlun-moe-route-weights...perf/kunlun-sequence-expansion)

本次改动以 [`fix/kunlun-moe-route-weights`](https://github.com/QIW9/sglang-kunlun/tree/9649bfa73f7d7461b1a8e1d9c5f8c60c3f92eb63) 为基线。分开提交时请先合入该分支包含的前置修复。

<!-- FIX #xxxx -->
<!-- 提交到目标仓库时，请用已分配的正式 Issue 编号替换上方占位并移除注释。 -->

### Problem and impact · 问题与影响

原实现对请求起点和累计偏移各调用一次 repeat_interleave，再对两组完整向量做加减。两次展开都能利用调用方已知的输出长度。

测试额外传入一行无效的填充元数据，并核对输出相邻列未被覆盖。

### Implementation · 实现方案

仅取前 N 个请求，在目标类型下合并起点与偏移，将输出元素总数传给 repeat_interleave。空输出直接返回，使用 copy_ 写入调用方提供的视图。

- [`sglang_kunlun/kernels/kernel_ops.py`](https://github.com/QIW9/sglang-kunlun/blob/f1bd816f790efcd914094c13f81e9224a0b59e64/sglang_kunlun/kernels/kernel_ops.py)
- [`test/test_kunlun_sequence_expansion.py`](https://github.com/QIW9/sglang-kunlun/blob/f1bd816f790efcd914094c13f81e9224a0b59e64/test/test_kunlun_sequence_expansion.py)

### Test environment and commands · 测试环境与命令

TencentOS Server 3.2，双卡 P800 OAM，驱动 5.0.21.43。Python 3.10.22，SGLang 0.5.14，PyTorch 2.9.0+cu128 经 torch_xmlir 适配，kunlun_ops 0.1.204，xspeedgate_ops 1.4.0，XCCL 3.1.8.1。

以下命令假设 `origin` 指向该 fork，已配置昆仑运行时和插件，工作区干净。

```bash
git fetch origin fix/kunlun-moe-route-weights perf/kunlun-sequence-expansion
git switch --detach origin/perf/kunlun-sequence-expansion
pre-commit run --from-ref origin/fix/kunlun-moe-route-weights --to-ref HEAD
pytest -q test/test_kunlun_sequence_expansion.py
pytest -q test
```

### Validation results · 验证结果

该分支在 P800 环境运行 `pytest -q test`，30 项通过。独立的 PyTorch 2.9.0 CPU 环境中，9 项通过，21 项因设备或可选依赖要求跳过。

新增 17 项通过，包括上游 seqlens_expand_triton、两种整数类型及跨步输出。宽度 256、128 行从 289.24 µs 降至 108.47 µs。

| Batch | Width | Before (µs) | After (µs) |
| --- | --- | --- | --- |
| 1 | 8 | 297.95 | 112.20 |
| 1 | 256 | 301.78 | 113.15 |
| 2 | 8 | 284.98 | 107.77 |
| 2 | 256 | 291.61 | 107.55 |
| 4 | 8 | 285.39 | 107.75 |
| 4 | 256 | 290.80 | 107.68 |
| 8 | 8 | 283.00 | 107.05 |
| 8 | 256 | 287.32 | 108.94 |
| 32 | 8 | 287.86 | 108.28 |
| 32 | 256 | 289.79 | 108.80 |
| 128 | 8 | 287.70 | 107.98 |
| 128 | 256 | 289.24 | 108.47 |

### Compatibility and limits · 兼容性与验证边界

仅测量位置展开。已知输出长度必须与有效请求长度之和相同。未据此推断完整 DSA 模型的端到端性能。

---

## Checklist (Required) · 必填检查清单

- [x] 所有变更文件已通过 [`pre-commit`](https://github.com/baidu-baige/sglang-kunlun/blob/main/CONTRIBUTING.md) 检查。
- [x] 使用 `git commit -s` 签署提交。
- [x] PR 标题已使用下列分类前缀。

---

## PR Type · 变更类型

- `[Kernel]` – 内核适配和算子实现
- `[Attention]` – 注意力后端和 KV 缓存访问

---

<details>
<summary><b>Detailed Checklist (Click to Expand) · 详细检查清单</b></summary>

<h3>1. 代码质量</h3>

<ul>
    <li>通过 <code>pre-commit</code> 检查，包括静态检查和格式化。</li>
    <li>关键行为有注释，变更范围和兼容性说明可供维护者核对。</li>
    <li>检查代码结构、可读性和可维护性。</li>
</ul>

<h3>2. 测试</h3>

<ul>
    <li>新增或更新相关单元测试。</li>
    <li>按适用范围运行集成测试，未覆盖的场景列在上文。</li>
    <li>检查已有测试仍通过。</li>
</ul>

<h3>3. DCO 合规</h3>

<p>本项目遵循 <a href="https://github.com/baidu-baige/sglang-kunlun/blob/main/DCO">Developer Certificate of Origin</a>。</p>

<ul>
    <li>每个提交均包含 <code>Signed-off-by:</code> 行。</li>
    <li>使用 <code>git commit -s</code> 添加签署信息。</li>
</ul>

<h3>4. 评审</h3>

<p>维护者可要求重构代码、补充测试、说明设计取舍，或建议改进性能、稳定性及可维护性。</p>

</details>
