<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# [Bugfix][Kernel][Attention][Speculative] 只向分页缓存提交每条草稿中已接受的前缀

## PR Description · 变更说明

[对应的 Issue 描述与复现步骤](https://github.com/QIW9/sglang-kunlun/blob/docs/p800-bugfixes/docs/p800-fixes/B11/issue.zh-CN.md) · [`c28efd9`](https://github.com/QIW9/sglang-kunlun/commit/c28efd9707f3e56a7988dc95a4a2d67062f53fd3) · [`fix/kunlun-paged-kv-layout...fix/kunlun-partial-kv-commit`](https://github.com/QIW9/sglang-kunlun/compare/fix/kunlun-paged-kv-layout...fix/kunlun-partial-kv-commit)

本次改动以 [`fix/kunlun-paged-kv-layout`](https://github.com/QIW9/sglang-kunlun/tree/48eea544d7a12d82e0cea78066994c4c489b9974) 为基线。分开提交时请先合入该分支包含的前置修复。

<!-- FIX #xxxx -->
<!-- 提交到目标仓库时，请用已分配的正式 Issue 编号替换上方占位并移除注释。 -->

### Problem and impact · 问题与影响

两条请求各有 3 个候选槽位，只需提交第 1 条的 1 行和第 2 条的 2 行。`set_kv_buffer_prefix_valid` 进入父类的连续行写入路径，P800 抛出 `0 compatible backends for target (cuda)`。普通的整批写入测试覆盖不到该接口。

无效行可能仍指向已有缓存，测试在所有槽位写入哨兵值以检查未提交区域。

### Implementation · 修复方案

检查槽位矩阵、每条请求的提交长度向量和稠密 K/V 行数。对每行比较列偏移和有效长度，按相同索引选出目标槽位与 K/V 行，复用分页写入接口。保留层覆盖与缩放参数，空批和全零提交直接返回。

- [`sglang_kunlun/hooks/mem_cache/kunlun_pools.py`](https://github.com/QIW9/sglang-kunlun/blob/c28efd9707f3e56a7988dc95a4a2d67062f53fd3/sglang_kunlun/hooks/mem_cache/kunlun_pools.py)
- [`test/test_kunlun_partial_kv_commit.py`](https://github.com/QIW9/sglang-kunlun/blob/c28efd9707f3e56a7988dc95a4a2d67062f53fd3/test/test_kunlun_partial_kv_commit.py)

### Test environment and commands · 测试环境与命令

TencentOS Server 3.2，双卡 P800 OAM，驱动 5.0.21.43。Python 3.10.22，SGLang 0.5.14，PyTorch 2.9.0+cu128 经 torch_xmlir 适配，kunlun_ops 0.1.204，xspeedgate_ops 1.4.0，XCCL 3.1.8.1。

以下命令假设 `origin` 指向该 fork，已配置昆仑运行时和插件，工作区干净。

```bash
git fetch origin fix/kunlun-paged-kv-layout fix/kunlun-partial-kv-commit
git switch --detach origin/fix/kunlun-partial-kv-commit
pre-commit run --from-ref origin/fix/kunlun-paged-kv-layout --to-ref HEAD
pytest -q test/test_kunlun_partial_kv_commit.py
pytest -q test
```

### Validation results · 验证结果

该分支在 P800 环境运行 `pytest -q test`，18 项通过。独立的 PyTorch 2.9.0 CPU 环境中，5 项通过，13 项因设备或可选依赖要求跳过。

- 新增 7 个用例在修复前有 6 个失败、1 个通过，修复后全部通过。涵盖部分提交、全部接受、全零、CPU 和设备索引、空批以及不匹配的形状。
- 双层缓存整块对比，验证跨页槽位、未提交后缀与 `layer_id_override`，确认其他层没有变化。

### Compatibility and limits · 兼容性与验证边界

基于 `fix/kunlun-paged-kv-layout`。按有效索引压缩时的 `nonzero` 可能引入设备同步。已验证接口语义，未运行完整 DFlash 模型、图捕获或吞吐评估。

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
