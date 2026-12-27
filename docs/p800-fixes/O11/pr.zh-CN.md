<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# [Kernel][Attention] 减少构建分块前缀 KV 索引时的设备同步

## PR Description · 变更说明

[对应的 Issue 描述与复现步骤](https://github.com/QIW9/sglang-kunlun/blob/docs/p800-bugfixes/docs/p800-fixes/O11/issue.zh-CN.md) · [`9f6db6c`](https://github.com/QIW9/sglang-kunlun/commit/9f6db6c15e10c763665fd75d395f9792aa650079) · [`fix/kunlun-moe-route-weights...perf/kunlun-prefix-indices`](https://github.com/QIW9/sglang-kunlun/compare/fix/kunlun-moe-route-weights...perf/kunlun-prefix-indices)

本次改动以 [`fix/kunlun-moe-route-weights`](https://github.com/QIW9/sglang-kunlun/tree/9649bfa73f7d7461b1a8e1d9c5f8c60c3f92eb63) 为基线。分开提交时请先合入该分支包含的前置修复。

<!-- FIX #xxxx -->
<!-- 提交到目标仓库时，请用已分配的正式 Issue 编号替换上方占位并移除注释。 -->

### Problem and impact · 问题与影响

每行在 Python 循环内读取请求编号、起点、长度和输出偏移。短前缀也会引入多次设备标量同步，批次越大开销越高。

单行两种长度都略有变慢，收益集中在多行批次。

### Implementation · 实现方案

空输出直接返回，单行在设备端索引。2 至 8 行在图捕获以外合并一次元数据传输，再分行复制。大批次或图捕获时根据行长度一次生成行号，再计算列号。

- [`sglang_kunlun/kernels/kernel_ops.py`](https://github.com/QIW9/sglang-kunlun/blob/9f6db6c15e10c763665fd75d395f9792aa650079/sglang_kunlun/kernels/kernel_ops.py)
- [`test/test_kunlun_prefix_indices.py`](https://github.com/QIW9/sglang-kunlun/blob/9f6db6c15e10c763665fd75d395f9792aa650079/test/test_kunlun_prefix_indices.py)

### Test environment and commands · 测试环境与命令

TencentOS Server 3.2，双卡 P800 OAM，驱动 5.0.21.43。Python 3.10.22，SGLang 0.5.14，PyTorch 2.9.0+cu128 经 torch_xmlir 适配，kunlun_ops 0.1.204，xspeedgate_ops 1.4.0，XCCL 3.1.8.1。

以下命令假设 `origin` 指向该 fork，已配置昆仑运行时和插件，工作区干净。

```bash
git fetch origin fix/kunlun-moe-route-weights perf/kunlun-prefix-indices
git switch --detach origin/perf/kunlun-prefix-indices
pre-commit run --from-ref origin/fix/kunlun-moe-route-weights --to-ref HEAD
pytest -q test/test_kunlun_prefix_indices.py
pytest -q test
```

### Validation results · 验证结果

该分支在 P800 环境运行 `pytest -q test`，38 项通过。独立的 PyTorch 2.9.0 CPU 环境中，13 项通过，25 项因设备或可选依赖要求跳过。

新增 25 项通过，包括 SGLang 分块前缀调用。宽度 256、128 行从 6945.56 µs 降至 148.14 µs。单行从 58.92 µs 升至 63.18 µs。完整对照如下。

| Batch | Width | Before (µs) | After (µs) |
| --- | --- | --- | --- |
| 1 | 8 | 59.20 | 62.23 |
| 1 | 256 | 58.92 | 63.18 |
| 2 | 8 | 118.35 | 94.66 |
| 2 | 256 | 118.60 | 95.46 |
| 4 | 8 | 221.23 | 104.31 |
| 4 | 256 | 213.18 | 104.80 |
| 8 | 8 | 421.91 | 131.01 |
| 8 | 256 | 417.85 | 131.84 |
| 32 | 8 | 1727.77 | 147.25 |
| 32 | 256 | 1746.07 | 146.75 |
| 128 | 8 | 6856.04 | 148.08 |
| 128 | 256 | 6945.56 | 148.14 |

### Compatibility and limits · 兼容性与验证边界

依赖上游按有效 token 总数精确分配输出。非捕获的小批次仍有一次主机同步。未测整机吞吐或所有图重放场景。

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
