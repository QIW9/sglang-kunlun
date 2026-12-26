<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# [Bugfix][Kernel][Attention] 在调用扩展分配算子前检查可用页并支持预计算页数

## PR Description · 变更说明

[对应的 Issue 描述与复现步骤](https://github.com/QIW9/sglang-kunlun/blob/docs/p800-bugfixes/docs/p800-fixes/B10/issue.zh-CN.md) · [`8aeba8b`](https://github.com/QIW9/sglang-kunlun/commit/8aeba8bd9746d362a16e80180f867b8e7730f36d) · [`main...fix/kunlun-extend-page-capacity`](https://github.com/QIW9/sglang-kunlun/compare/main...fix/kunlun-extend-page-capacity)

<!-- FIX #xxxx -->
<!-- 提交到目标仓库时，请用已分配的正式 Issue 编号替换上方占位并移除注释。 -->

### Problem and impact · 问题与影响

页大小为 128、前缀长度为 0、目标长度为 129 时需要 2 页。在只有 1 页的情况下，昆仑子类仍先调用分配算子。即使容量足够，使用父类支持的 `num_new_pages=2` 也会得到 `TypeError: unexpected keyword argument`。

测试替换了缺页场景中的算子，以检测是否发生了过早调用。没有向实际算子传入不足的页号列表。

### Implementation · 修复方案

增加可选页数参数。空扩展直接返回空的 int64 张量。其余请求优先使用传入页数，否则由主机长度计算。可排序池在页数不足时合并回收页，确认容量后才分配并扣减实际页数。调试模式下核对算子返回的高 32 位计数。

- [`sglang_kunlun/hooks/mem_cache/kunlun_allocator.py`](https://github.com/QIW9/sglang-kunlun/blob/8aeba8bd9746d362a16e80180f867b8e7730f36d/sglang_kunlun/hooks/mem_cache/kunlun_allocator.py)
- [`test/test_kunlun_extend_allocator.py`](https://github.com/QIW9/sglang-kunlun/blob/8aeba8bd9746d362a16e80180f867b8e7730f36d/test/test_kunlun_extend_allocator.py)

### Test environment and commands · 测试环境与命令

TencentOS Server 3.2，双卡 P800 OAM，驱动 5.0.21.43。Python 3.10.22，SGLang 0.5.14，PyTorch 2.9.0+cu128 经 torch_xmlir 适配，kunlun_ops 0.1.204，xspeedgate_ops 1.4.0，XCCL 3.1.8.1。

以下命令假设 `origin` 指向该 fork，已配置昆仑运行时和插件，工作区干净。

```bash
git fetch origin main fix/kunlun-extend-page-capacity
git switch --detach origin/fix/kunlun-extend-page-capacity
pre-commit run --from-ref origin/main --to-ref HEAD
pytest -q test/test_kunlun_extend_allocator.py
pytest -q test
```

### Validation results · 验证结果

该分支在 P800 环境运行 `pytest -q test`，12 项通过。独立的 PyTorch 2.9.0 CPU 环境中，6 项通过，6 项因设备或可选依赖要求跳过。

- 5 个原先失败的 CPU 测试通过，覆盖有无预计算值、缺页时不调用算子、回收后可分配和空扩展。
- P800 上 `USE_FAST_ALLOC_EXTEND_KUNLUN=0` 与 `1` 的恰好满池样例都通过。另核对 1584 组分配结果及剩余容量，含 5 种页大小、不同批量和真实容量不足。

### Compatibility and limits · 兼容性与验证边界

该分支针对昆仑子类。调用方提供的计数应与同一批长度一致。零空闲页但全部请求仍可在当前页内扩展的情形由 B12 单独覆盖，B12 的扩展矩阵已包含这里的 1584 组。

---

## Checklist (Required) · 必填检查清单

- [x] 所有变更文件已通过 [`pre-commit`](https://github.com/baidu-baige/sglang-kunlun/blob/main/CONTRIBUTING.md) 检查。
- [x] 使用 `git commit -s` 签署提交。
- [x] PR 标题已使用下列分类前缀。

---

## PR Type · 变更类型

- `[Bugfix]` – 缺陷修复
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
