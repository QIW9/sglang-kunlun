<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# [Bugfix][Kernel][MoE] 修正分组 sigmoid 门控的算子参数和空批次处理

## PR Description · 变更说明

[对应的 Issue 描述与复现步骤](https://github.com/QIW9/sglang-kunlun/blob/docs/p800-bugfixes/docs/p800-fixes/B14/issue.zh-CN.md) · [`2f4322f`](https://github.com/QIW9/sglang-kunlun/commit/2f4322f8f22d2c36f44462f96db873085a6eb852) · [`main...fix/kunlun-moe-gate-dispatch`](https://github.com/QIW9/sglang-kunlun/compare/main...fix/kunlun-moe-gate-dispatch)

<!-- FIX #xxxx -->
<!-- 提交到目标仓库时，请用已分配的正式 Issue 编号替换上方占位并移除注释。 -->

### Problem and impact · 问题与影响

`sgl_kernel.moe_fused_gate` 将统计张量命名为 `block_static`。当前运行时要求 `block_statistic`，调用时抛出 `TypeError`，无法写回专家编号和门控权重。另一种触发方式是输入零行，原实现仍会尝试启动内核。

偏置参与专家排名。比较时按专家编号配对权重，避免把同一组专家的返回顺序差异误当成数值错误。

### Implementation · 修复方案

将统计缓冲区按算子的正式参数名传入，保留其 INT32 类型及 `[12, experts]` 布局。先创建目标形状的权重和编号，在零 token 时直接返回。数值测试用每组最大的两个校正分数之和选组，最终权重取自未加偏置的 sigmoid。

- [`sglang_kunlun/kernels/sgl_kernel_kunlun/top_k.py`](https://github.com/QIW9/sglang-kunlun/blob/2f4322f8f22d2c36f44462f96db873085a6eb852/sglang_kunlun/kernels/sgl_kernel_kunlun/top_k.py)
- [`test/test_kunlun_moe_gate.py`](https://github.com/QIW9/sglang-kunlun/blob/2f4322f8f22d2c36f44462f96db873085a6eb852/test/test_kunlun_moe_gate.py)

### Test environment and commands · 测试环境与命令

TencentOS Server 3.2，双卡 P800 OAM，驱动 5.0.21.43。Python 3.10.22，SGLang 0.5.14，PyTorch 2.9.0+cu128 经 torch_xmlir 适配，kunlun_ops 0.1.204，xspeedgate_ops 1.4.0，XCCL 3.1.8.1。

以下命令假设 `origin` 指向该 fork，已配置昆仑运行时和插件，工作区干净。

```bash
git fetch origin main fix/kunlun-moe-gate-dispatch
git switch --detach origin/fix/kunlun-moe-gate-dispatch
pre-commit run --from-ref origin/main --to-ref HEAD
pytest -q test/test_kunlun_moe_gate.py
pytest -q test
```

### Validation results · 验证结果

该分支在 P800 环境运行 `pytest -q test`，10 项通过。独立的 PyTorch 2.9.0 CPU 环境中，4 项通过，6 项因设备或可选依赖要求跳过。

- 新增的 5 项测试在原实现均失败，修复后全部通过。3 项覆盖调用约定和空输入，2 项用 P800 实际算子核对两种缩放模式。
- FP32 权重按专家编号对齐后与 PyTorch 参考比较，容差为 `rtol=1e-4`、`atol=1e-6`。

### Compatibility and limits · 兼容性与验证边界

本分支限定于 `moe_fused_gate` 的直接调用，保留该入口对融合共享专家的限制。上层分组路由与共享专家另见 B18。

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
