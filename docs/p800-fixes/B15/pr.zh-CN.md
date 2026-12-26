<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# [Bugfix][Kernel][MoE] 分组路由关闭归一化时保留原始 sigmoid 权重

## PR Description · 变更说明

[对应的 Issue 描述与复现步骤](https://github.com/QIW9/sglang-kunlun/blob/docs/p800-bugfixes/docs/p800-fixes/B15/issue.zh-CN.md) · [`9649bfa`](https://github.com/QIW9/sglang-kunlun/commit/9649bfa73f7d7461b1a8e1d9c5f8c60c3f92eb63) · [`main...fix/kunlun-moe-route-weights`](https://github.com/QIW9/sglang-kunlun/compare/main...fix/kunlun-moe-route-weights)

<!-- FIX #xxxx -->
<!-- 提交到目标仓库时，请用已分配的正式 Issue 编号替换上方占位并移除注释。 -->

### Problem and impact · 问题与影响

`grouped_topk` 忽略 `renormalize=False`。选择的专家编号正确，但实际权重经过归一化，改变了各专家对输出的贡献。在一组固定输入中，每个权重应为 0.75，实际只有 0.375，整个调用没有报错。

只比较专家编号会漏报。应在相同输入和编号下单独核对权重，并保留归一化开启时的对照组。

### Implementation · 修复方案

保留昆仑算子产生的编号和开启归一化时的结果。关闭时按编号读取原始 logits，转 FP32 后计算 sigmoid，仅应用一次缩放。首个准备提交统一同文件的格式并保留算子注册，功能变更和测试在后续提交中。

- [`sglang_kunlun/kernels/kernel_ops.py`](https://github.com/QIW9/sglang-kunlun/blob/9649bfa73f7d7461b1a8e1d9c5f8c60c3f92eb63/sglang_kunlun/kernels/kernel_ops.py)
- [`test/test_kunlun_grouped_weights.py`](https://github.com/QIW9/sglang-kunlun/blob/9649bfa73f7d7461b1a8e1d9c5f8c60c3f92eb63/test/test_kunlun_grouped_weights.py)

### Test environment and commands · 测试环境与命令

TencentOS Server 3.2，双卡 P800 OAM，驱动 5.0.21.43。Python 3.10.22，SGLang 0.5.14，PyTorch 2.9.0+cu128 经 torch_xmlir 适配，kunlun_ops 0.1.204，xspeedgate_ops 1.4.0，XCCL 3.1.8.1。

以下命令假设 `origin` 指向该 fork，已配置昆仑运行时和插件，工作区干净。

```bash
git fetch origin main fix/kunlun-moe-route-weights
git switch --detach origin/fix/kunlun-moe-route-weights
pre-commit run --from-ref origin/main --to-ref HEAD
pytest -q test/test_kunlun_grouped_weights.py
pytest -q test
```

### Validation results · 验证结果

该分支在 P800 环境运行 `pytest -q test`，13 项通过。独立的 PyTorch 2.9.0 CPU 环境中，1 项通过，12 项因设备或可选依赖要求跳过。

- 新增 8 项测试，原实现 4 项失败，修复后 8 项通过。覆盖 64、128、256 专家，top-k 为 2、4、8，缩放为 1.0、1.5、0.75。
- 同时检查两个调用入口、并列分数、负偏置、空输入和已归一化的对照组，按编号和权重分别断言。

### Compatibility and limits · 兼容性与验证边界

只修改带校正偏置的分组 sigmoid 路由。单组 384 专家的 Kimi 专用接口有自己的缩放规则，另见 B19。

---

## Checklist (Required) · 必填检查清单

- [x] 所有变更文件已通过 [`pre-commit`](https://github.com/baidu-baige/sglang-kunlun/blob/main/CONTRIBUTING.md) 检查。
- [x] 使用 `git commit -s` 签署提交。
- [x] PR 标题已使用下列分类前缀。

---

## PR Type · 变更类型

- `[Bugfix]` – 缺陷修复
- `[Kernel]` – 内核适配和算子实现
- `[MoE]` – 混合专家、路由和 token 分发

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
