<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# [Bugfix][Kernel][Attention] 让预填充、解码和推测验证遵循逐层注意力缩放

## PR Description · 变更说明

[对应的 Issue 描述与复现步骤](https://github.com/QIW9/sglang-kunlun/blob/docs/p800-bugfixes/docs/p800-fixes/B24/issue.zh-CN.md) · [`9129260`](https://github.com/QIW9/sglang-kunlun/commit/912926057334968e457f52c61aad50a130ed62af) · [`fix/kunlun-mixed-batch-metadata...fix/kunlun-attention-scale`](https://github.com/QIW9/sglang-kunlun/compare/fix/kunlun-mixed-batch-metadata...fix/kunlun-attention-scale)

本次改动以 [`fix/kunlun-mixed-batch-metadata`](https://github.com/QIW9/sglang-kunlun/tree/9557b94446119a8316a4442588ca0852ca18a91a) 为基线。分开提交时请先合入该分支包含的前置修复。

<!-- FIX #xxxx -->
<!-- 提交到目标仓库时，请用已分配的正式 Issue 编号替换上方占位并移除注释。 -->

### Problem and impact · 问题与影响

当 layer.scaling 不等于头维度平方根的倒数时，昆仑 MHA 仍按默认系数计算。形状和返回类型正常，注意力分布却发生变化。

预填充算子的 alpha 乘在内置系数上。直接传绝对系数会使它被缩放两次。

### Implementation · 修复方案

对两条预填充路径计算 `alpha = scale / default_scale`。解码和推测路径使用绝对缩放值。未提供缩放的层沿用各算子的默认行为。

- [`sglang_kunlun/hooks/layers/attention/kunlun_backend.py`](https://github.com/QIW9/sglang-kunlun/blob/912926057334968e457f52c61aad50a130ed62af/sglang_kunlun/hooks/layers/attention/kunlun_backend.py)
- [`test/test_kunlun_attention_scale.py`](https://github.com/QIW9/sglang-kunlun/blob/912926057334968e457f52c61aad50a130ed62af/test/test_kunlun_attention_scale.py)

### Test environment and commands · 测试环境与命令

TencentOS Server 3.2，双卡 P800 OAM，驱动 5.0.21.43。Python 3.10.22，SGLang 0.5.14，PyTorch 2.9.0+cu128 经 torch_xmlir 适配，kunlun_ops 0.1.204，xspeedgate_ops 1.4.0，XCCL 3.1.8.1。

以下命令假设 `origin` 指向该 fork，已配置昆仑运行时和插件，工作区干净。

```bash
git fetch origin fix/kunlun-mixed-batch-metadata fix/kunlun-attention-scale
git switch --detach origin/fix/kunlun-attention-scale
pre-commit run --from-ref origin/fix/kunlun-mixed-batch-metadata --to-ref HEAD
pytest -q test/test_kunlun_attention_scale.py
pytest -q test
```

### Validation results · 验证结果

该分支在 P800 环境运行 `pytest -q test`，29 项通过。独立的 PyTorch 2.9.0 CPU 环境中，1 项通过，28 项因设备或可选依赖要求跳过。

修复前默认系数 5 项通过，自定义系数 5 项失败。修复后 10 项全部通过，绝对和相对容差均为 0.002。B24 集成版的普通与混合调度各 44/44 匹配 CPU，另有 21/21 条混合调度对照一致。

### Compatibility and limits · 兼容性与验证边界

数值断言覆盖 FP16 MHA。服务对照用于验证默认路径，未验证 MLA 或自定义缩放模型的整机结果。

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
