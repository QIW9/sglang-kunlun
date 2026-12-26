<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# [Bugfix][Kernel][MoE] 在分组门控分发时直接选择昆仑算子

## PR Description · 变更说明

[对应的 Issue 描述与复现步骤](https://github.com/QIW9/sglang-kunlun/blob/docs/p800-bugfixes/docs/p800-fixes/B18/issue.zh-CN.md) · [`0bdfbd6`](https://github.com/QIW9/sglang-kunlun/commit/0bdfbd696cd0c7671103ba1b084348ee5d142809) · [`fix/kunlun-moe-route-weights...fix/kunlun-grouped-router-backend`](https://github.com/QIW9/sglang-kunlun/compare/fix/kunlun-moe-route-weights...fix/kunlun-grouped-router-backend)

本次改动以 [`fix/kunlun-moe-route-weights`](https://github.com/QIW9/sglang-kunlun/tree/9649bfa73f7d7461b1a8e1d9c5f8c60c3f92eb63) 为基线。分开提交时请先合入该分支包含的前置修复。

<!-- FIX #xxxx -->
<!-- 提交到目标仓库时，请用已分配的正式 Issue 编号替换上方占位并移除注释。 -->

### Problem and impact · 问题与影响

上层 `select_experts` 处理带偏置的多组、单专家或融合共享专家配置时，仍可能进入 FlashInfer。实测抛出 `BackendSupportedError`，提示 `fused_topk_deepseek does not support compute capability 80`。仅关闭 FlashInfer 环境开关没有阻止该分发。

通过 select_experts 进入上游分发逻辑。直接调用底层算子会跳过出错的后端选择。

### Implementation · 修复方案

对有校正偏置、路由专家数为 1 至 8、总专家数最多 512 的配置，在 CUDA 专用分发前选择昆仑分组内核。保留单组 384 专家的专用路径。路由后按数量追加逻辑共享编号及权重，再进入原有后处理。

- [`sglang_kunlun/hooks/layers/moe/topk.py`](https://github.com/QIW9/sglang-kunlun/blob/0bdfbd696cd0c7671103ba1b084348ee5d142809/sglang_kunlun/hooks/layers/moe/topk.py)
- [`test/test_kunlun_grouped_backend.py`](https://github.com/QIW9/sglang-kunlun/blob/0bdfbd696cd0c7671103ba1b084348ee5d142809/test/test_kunlun_grouped_backend.py)

### Test environment and commands · 测试环境与命令

TencentOS Server 3.2，双卡 P800 OAM，驱动 5.0.21.43。Python 3.10.22，SGLang 0.5.14，PyTorch 2.9.0+cu128 经 torch_xmlir 适配，kunlun_ops 0.1.204，xspeedgate_ops 1.4.0，XCCL 3.1.8.1。

以下命令假设 `origin` 指向该 fork，已配置昆仑运行时和插件，工作区干净。

```bash
git fetch origin fix/kunlun-moe-route-weights fix/kunlun-grouped-router-backend
git switch --detach origin/fix/kunlun-grouped-router-backend
pre-commit run --from-ref origin/fix/kunlun-moe-route-weights --to-ref HEAD
pytest -q test/test_kunlun_grouped_backend.py
pytest -q test
```

### Validation results · 验证结果

该分支在 P800 环境运行 `pytest -q test`，33 项通过。独立的 PyTorch 2.9.0 CPU 环境中，1 项通过，32 项因设备或可选依赖要求跳过。

- 最初 8 项设备用例全部复现，随后补充单专家和共享槽位组合，最终 20 项均通过。覆盖 0/4 个 token、两种归一化状态、显式和缺省缩放。
- 另测 8 组配置，每组共享专家数取 0、1、2。24 组均核对专家集合、路由权重和以及共享列。

### Compatibility and limits · 兼容性与验证边界

保留无偏置和超出本分发范围的原路径。这里只验证逻辑编号和本地权重，未实测 DeepEP 跨进程重映射或大模型专家并行。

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
