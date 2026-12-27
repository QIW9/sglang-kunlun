<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# [Kernel][Attention] 为 Qwen3 增加可选的 QKV 拆分、归一化和 RoPE 融合路径

## PR Description · 变更说明

[对应的 Issue 描述与复现步骤](https://github.com/QIW9/sglang-kunlun/blob/docs/p800-bugfixes/docs/p800-fixes/O8/issue.zh-CN.md) · [`04d616e`](https://github.com/QIW9/sglang-kunlun/commit/04d616ef6a40a75fc82925f6a5c2d742fb09954d) · [`integration/p800-core...perf/kunlun-qwen3-fused-rope`](https://github.com/QIW9/sglang-kunlun/compare/integration/p800-core...perf/kunlun-qwen3-fused-rope)

本次改动以 [`integration/p800-core`](https://github.com/QIW9/sglang-kunlun/tree/c63ca664e4bf7d3c26849a24874c94abe7724b86) 为基线。分开提交时请先合入该分支包含的前置修复。

<!-- FIX #xxxx -->
<!-- 提交到目标仓库时，请用已分配的正式 Issue 编号替换上方占位并移除注释。 -->

### Problem and impact · 问题与影响

Qwen3 的 QKV 投影后需要拆分、两次 RMSNorm 与旋转编码。逐层调度这些操作增加小批次解码开销。直接传入二维 RoPE 缓存也不符合昆仑融合算子的布局要求。

40,960 个位置的打包表额外占 40 MiB。单组短测不能推断其他模型或并发下的收益。

### Implementation · 实现方案

将余弦和正弦分别扩展为 [2, 1, 位置数, 128] 的 FP32 表。根据源张量身份和版本复用。捕获期间不新建表。算子报错后停用该层的融合，交回原实现。

- [`sglang_kunlun/hooks/models/__init__.py`](https://github.com/QIW9/sglang-kunlun/blob/04d616ef6a40a75fc82925f6a5c2d742fb09954d/sglang_kunlun/hooks/models/__init__.py)
- [`sglang_kunlun/hooks/models/qwen3.py`](https://github.com/QIW9/sglang-kunlun/blob/04d616ef6a40a75fc82925f6a5c2d742fb09954d/sglang_kunlun/hooks/models/qwen3.py)
- [`test/test_kunlun_qwen3_fusion.py`](https://github.com/QIW9/sglang-kunlun/blob/04d616ef6a40a75fc82925f6a5c2d742fb09954d/test/test_kunlun_qwen3_fusion.py)

### Test environment and commands · 测试环境与命令

TencentOS Server 3.2，双卡 P800 OAM，驱动 5.0.21.43。Python 3.10.22，SGLang 0.5.14，PyTorch 2.9.0+cu128 经 torch_xmlir 适配，kunlun_ops 0.1.204，xspeedgate_ops 1.4.0，XCCL 3.1.8.1。

以下命令假设 `origin` 指向该 fork，已配置昆仑运行时和插件，工作区干净。

```bash
git fetch origin integration/p800-core perf/kunlun-qwen3-fused-rope
git switch --detach origin/perf/kunlun-qwen3-fused-rope
pre-commit run --from-ref origin/integration/p800-core --to-ref HEAD
pytest -q test/test_kunlun_qwen3_fusion.py
pytest -q test
```

### Validation results · 验证结果

该分支在 P800 环境运行 `pytest -q test`，39 项通过。独立的 PyTorch 2.9.0 CPU 环境中，19 项通过，20 项因设备或可选依赖要求跳过。

分支测试包含 8 组 P800 算子对照和 5 项打包、缓存与回退测试。优化集成版开关两组各 44/44 匹配 CPU。固定 8 路、128 输入、32 输出，预热 2 次后测 9 次，72 条输出完全一致。请求中位数由 171.28 ms 降至 158.28 ms。

### Compatibility and limits · 兼容性与验证边界

只覆盖本机两卡和这组生成配置。支持每卡 8 或 16 个查询头、4 个 KV 头和 128 维 NeoX 表。其他形状、无版本计数的缓存和量化层使用原路径。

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
