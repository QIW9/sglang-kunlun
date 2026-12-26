<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# [Bugfix][Kernel][Attention] 按物理头宽补齐分页缓存中的 V

## PR Description · 变更说明

[对应的 Issue 描述与复现步骤](https://github.com/QIW9/sglang-kunlun/blob/docs/p800-bugfixes/docs/p800-fixes/B7/issue.zh-CN.md) · [`0f3b2a8`](https://github.com/QIW9/sglang-kunlun/commit/0f3b2a8656ab332355f7a6eb5281f44721a447cb) · [`fix/kunlun-paged-kv-layout...fix/kunlun-kv-value-padding`](https://github.com/QIW9/sglang-kunlun/compare/fix/kunlun-paged-kv-layout...fix/kunlun-kv-value-padding)

本次改动以 [`fix/kunlun-paged-kv-layout`](https://github.com/QIW9/sglang-kunlun/tree/48eea544d7a12d82e0cea78066994c4c489b9974) 为基线。分开提交时请先合入该分支包含的前置修复。

<!-- FIX #xxxx -->
<!-- 提交到目标仓库时，请用已分配的正式 Issue 编号替换上方占位并移除注释。 -->

### Problem and impact · 问题与影响

在四头 FP16 缓存中跨页写入 7 个槽位，算子正常返回。逐头回读时 K 与输入完全一致，V 的有效区域已经变化。只检查服务能否启动或张量形状，无法发现这一静默错误。

按每个头的内容核对，不能只检查张量形状或算子返回值。

### Implementation · 修复方案

用物理宽度减去实际输入 V 的最后一维，仅补齐缺少的部分。校验 K/V 的维度、K 的物理宽度、V 的范围以及槽位数和头数，兼容 token 在前和头在前的两种排列。保留 B2 的四维页布局和写入算子。

- [`sglang_kunlun/hooks/mem_cache/kunlun_pools.py`](https://github.com/QIW9/sglang-kunlun/blob/0f3b2a8656ab332355f7a6eb5281f44721a447cb/sglang_kunlun/hooks/mem_cache/kunlun_pools.py)
- [`test/test_kunlun_value_padding.py`](https://github.com/QIW9/sglang-kunlun/blob/0f3b2a8656ab332355f7a6eb5281f44721a447cb/test/test_kunlun_value_padding.py)

### Test environment and commands · 测试环境与命令

TencentOS Server 3.2，双卡 P800 OAM，驱动 5.0.21.43。Python 3.10.22，SGLang 0.5.14，PyTorch 2.9.0+cu128 经 torch_xmlir 适配，kunlun_ops 0.1.204，xspeedgate_ops 1.4.0，XCCL 3.1.8.1。

以下命令假设 `origin` 指向该 fork，已配置昆仑运行时和插件，工作区干净。

```bash
git fetch origin fix/kunlun-paged-kv-layout fix/kunlun-kv-value-padding
git switch --detach origin/fix/kunlun-kv-value-padding
pre-commit run --from-ref origin/fix/kunlun-paged-kv-layout --to-ref HEAD
pytest -q test/test_kunlun_value_padding.py
pytest -q test
```

### Validation results · 验证结果

该分支在 P800 环境运行 `pytest -q test`，31 项通过。独立的 PyTorch 2.9.0 CPU 环境中，22 项通过，9 项因设备或可选依赖要求跳过。

- CPU 上 17 个形状及边界用例从 11 失败、6 通过变为全部通过。覆盖输入已经补齐、声明宽度不同、头数不符、V 过宽及行数不符。
- P800 上分别以 128/96、128/64、192/128 跨页写入并逐值回读。3 组均保留全部头的有效数据且填充区全零。

### Compatibility and limits · 兼容性与验证边界

基于 `fix/kunlun-paged-kv-layout`。验证范围为 MHA 写入和回读。未用该算子测试推断所有异维模型的端到端质量或量化缓存行为。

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
