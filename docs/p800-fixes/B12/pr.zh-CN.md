<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# [Bugfix][Kernel][Attention] 在没有空闲页时允许沿用当前页扩展

## PR Description · 变更说明

[对应的 Issue 描述与复现步骤](https://github.com/QIW9/sglang-kunlun/blob/docs/p800-bugfixes/docs/p800-fixes/B12/issue.zh-CN.md) · [`a62ed6f`](https://github.com/QIW9/sglang-kunlun/commit/a62ed6f9e20b87ea02fd879008b695bb730674e1) · [`fix/kunlun-extend-page-capacity...fix/kunlun-in-page-extend`](https://github.com/QIW9/sglang-kunlun/compare/fix/kunlun-extend-page-capacity...fix/kunlun-in-page-extend)

本次改动以 [`fix/kunlun-extend-page-capacity`](https://github.com/QIW9/sglang-kunlun/tree/8aeba8bd9746d362a16e80180f867b8e7730f36d) 为基线。分开提交时请先合入该分支包含的前置修复。

<!-- FIX #xxxx -->
<!-- 提交到目标仓库时，请用已分配的正式 Issue 编号替换上方占位并移除注释。 -->

### Problem and impact · 问题与影响

两条请求分别从 124、127 个 token 扩展到 126、128 个 token。每条都能放在已有页内。空闲列表一旦为空，父类的昆仑钩子和昆仑分配器子类都会报 `0 Tensor length`，随后 `alloc_extend_forward` 返回错误码 1。有一个空闲页时结果正确。

已有页仍有空位，分配器只需给出页内偏移。用尚有一页空闲的同一输入作为对照。

### Implementation · 修复方案

在父类钩子和昆仑子类中先完成真实容量判断。仅当允许扩展且页表为空时，向算子提供同设备同类型的单元素零张量。占位值不进入空闲表、不参与分配。父类钩子也在空扩展时提前返回。

- [`sglang_kunlun/hooks/mem_cache/common.py`](https://github.com/QIW9/sglang-kunlun/blob/a62ed6f9e20b87ea02fd879008b695bb730674e1/sglang_kunlun/hooks/mem_cache/common.py)
- [`sglang_kunlun/hooks/mem_cache/kunlun_allocator.py`](https://github.com/QIW9/sglang-kunlun/blob/a62ed6f9e20b87ea02fd879008b695bb730674e1/sglang_kunlun/hooks/mem_cache/kunlun_allocator.py)
- [`test/test_kunlun_extend_allocator.py`](https://github.com/QIW9/sglang-kunlun/blob/a62ed6f9e20b87ea02fd879008b695bb730674e1/test/test_kunlun_extend_allocator.py)

### Test environment and commands · 测试环境与命令

TencentOS Server 3.2，双卡 P800 OAM，驱动 5.0.21.43。Python 3.10.22，SGLang 0.5.14，PyTorch 2.9.0+cu128 经 torch_xmlir 适配，kunlun_ops 0.1.204，xspeedgate_ops 1.4.0，XCCL 3.1.8.1。

以下命令假设 `origin` 指向该 fork，已配置昆仑运行时和插件，工作区干净。

```bash
git fetch origin fix/kunlun-extend-page-capacity fix/kunlun-in-page-extend
git switch --detach origin/fix/kunlun-in-page-extend
pre-commit run --from-ref origin/fix/kunlun-extend-page-capacity --to-ref HEAD
pytest -q test/test_kunlun_extend_allocator.py
pytest -q test
```

### Validation results · 验证结果

该分支在 P800 环境运行 `pytest -q test`，15 项通过。独立的 PyTorch 2.9.0 CPU 环境中，7 项通过，8 项因设备或可选依赖要求跳过。

- 新增 3 个用例修复前均失败。CPU 检查临时输入与真实空闲表相互独立，两个 P800 用例分别运行父类钩子和昆仑子类，核对输出、容量及空扩展。
- 设备上的 1752 组对照全部通过。涵盖两种内核、页大小 16 到 256、批量 1 到 32、提供和省略页数、刚好够用、确实不足以及零空闲页。含 B10 的 1584 组。

### Compatibility and limits · 兼容性与验证边界

基于 `fix/kunlun-extend-page-capacity`。仅为已通过容量判断的页内扩展提供临时张量。验证到分配器接口，未把该错误计为另一次端到端服务退出。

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
