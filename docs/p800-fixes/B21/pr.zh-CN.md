<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# [Bugfix][Kernel][Speculative] 将草稿缓存位置写回调用方的 INT64 缓冲区

## PR Description · 变更说明

[对应的 Issue 描述与复现步骤](https://github.com/QIW9/sglang-kunlun/blob/docs/p800-bugfixes/docs/p800-fixes/B21/issue.zh-CN.md) · [`681d4ce`](https://github.com/QIW9/sglang-kunlun/commit/681d4cebe70db7bae2e98a7d9d77b40e62c65e47) · [`fix/kunlun-moe-route-weights...fix/kunlun-draft-cache-locations`](https://github.com/QIW9/sglang-kunlun/compare/fix/kunlun-moe-route-weights...fix/kunlun-draft-cache-locations)

本次改动以 [`fix/kunlun-moe-route-weights`](https://github.com/QIW9/sglang-kunlun/tree/9649bfa73f7d7461b1a8e1d9c5f8c60c3f92eb63) 为基线。分开提交时请先合入该分支包含的前置修复。

<!-- FIX #xxxx -->
<!-- 提交到目标仓库时，请用已分配的正式 Issue 编号替换上方占位并移除注释。 -->

### Problem and impact · 问题与影响

EAGLE 使用 INT64 的 `out_cache_loc`。昆仑算子原地写入 INT32 张量，原实现传入临时转换结果后直接丢弃。调用正常返回，但后续读取的仍是原来的槽位值。

可用 CPU 模拟用例隔离写回问题，设备用例通过 SGLang 的 `assign_draft_cache_locs_contiguous` 入口调用。

### Implementation · 修复方案

连续 INT32 直接写入。其他布局或类型使用连续的 INT32 临时张量，算子返回后用 `copy_` 写回，空输出直接返回。

- [`sglang_kunlun/kernels/kernel_ops.py`](https://github.com/QIW9/sglang-kunlun/blob/681d4cebe70db7bae2e98a7d9d77b40e62c65e47/sglang_kunlun/kernels/kernel_ops.py)
- [`test/test_kunlun_draft_cache_locs.py`](https://github.com/QIW9/sglang-kunlun/blob/681d4cebe70db7bae2e98a7d9d77b40e62c65e47/test/test_kunlun_draft_cache_locs.py)

### Test environment and commands · 测试环境与命令

TencentOS Server 3.2，双卡 P800 OAM，驱动 5.0.21.43。Python 3.10.22，SGLang 0.5.14，PyTorch 2.9.0+cu128 经 torch_xmlir 适配，kunlun_ops 0.1.204，xspeedgate_ops 1.4.0，XCCL 3.1.8.1。

以下命令假设 `origin` 指向该 fork，已配置昆仑运行时和插件，工作区干净。

```bash
git fetch origin fix/kunlun-moe-route-weights fix/kunlun-draft-cache-locations
git switch --detach origin/fix/kunlun-draft-cache-locations
pre-commit run --from-ref origin/fix/kunlun-moe-route-weights --to-ref HEAD
pytest -q test/test_kunlun_draft_cache_locs.py
pytest -q test
```

### Validation results · 验证结果

该分支在 P800 环境运行 `pytest -q test`，20 项通过。独立的 PyTorch 2.9.0 CPU 环境中，2 项通过，18 项因设备或可选依赖要求跳过。

修复前 7 项中 4 项失败，模拟用例读到四个 -1。修复后 7 项全部通过，包括 6 组设备对照，覆盖 (top-k, 步数) 为 (1, 3)、(2, 4)、(1, 1)。

### Compatibility and limits · 兼容性与验证边界

验证范围为连续草稿位置分配和写回。未运行完整 EAGLE 模型，也未改变多页草稿分配规则。

---

## Checklist (Required) · 必填检查清单

- [x] 所有变更文件已通过 [`pre-commit`](https://github.com/baidu-baige/sglang-kunlun/blob/main/CONTRIBUTING.md) 检查。
- [x] 使用 `git commit -s` 签署提交。
- [x] PR 标题已使用下列分类前缀。

---

## PR Type · 变更类型

- `[Bugfix]` – 缺陷修复
- `[Kernel]` – 内核适配和算子实现
- `[Speculative]` – 推测解码路径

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
