<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# [Bugfix][Kernel][MoE] 接入 Kimi K2 单组 384 专家门控

## PR Description · 变更说明

[对应的 Issue 描述与复现步骤](https://github.com/QIW9/sglang-kunlun/blob/docs/p800-bugfixes/docs/p800-fixes/B19/issue.zh-CN.md) · [`c9fde22`](https://github.com/QIW9/sglang-kunlun/commit/c9fde2227c5d804ba3394060e0421a637d3164a6) · [`fix/kunlun-moe-topk-stubs...fix/kunlun-kimi-router`](https://github.com/QIW9/sglang-kunlun/compare/fix/kunlun-moe-topk-stubs...fix/kunlun-kimi-router)

本次改动以 [`fix/kunlun-moe-topk-stubs`](https://github.com/QIW9/sglang-kunlun/tree/762f7835dae2d895403915a7eeafd97235238c49) 为基线。分开提交时请先合入该分支包含的前置修复。

<!-- FIX #xxxx -->
<!-- 提交到目标仓库时，请用已分配的正式 Issue 编号替换上方占位并移除注释。 -->

### Problem and impact · 问题与影响

当专家数为 384、专家组数为 1 时，SGLang 调用 `sgl_kernel.kimi_k2_moe_fused_gate`。插件中的占位函数抛出 `NotImplementedError`，尽管本地算子库提供了对应内核。

384 专家且只有一个组时会进入专用分支。多组的通用门控测试不能覆盖该入口。

### Implementation · 修复方案

在插件初始化时绑定专用函数，以连续输入调用 `kunlun_ops.moe_fused_gate_kimi_k2`。将缺省缩放转换为单位系数，保留归一化开关和输出缩放语义。零行输入返回空的 FP32 权重和 INT32 编号。

- [`sglang_kunlun/bootstrap/sgl_kernel_stub.py`](https://github.com/QIW9/sglang-kunlun/blob/c9fde2227c5d804ba3394060e0421a637d3164a6/sglang_kunlun/bootstrap/sgl_kernel_stub.py)
- [`sglang_kunlun/kernels/sgl_kernel_kunlun/top_k.py`](https://github.com/QIW9/sglang-kunlun/blob/c9fde2227c5d804ba3394060e0421a637d3164a6/sglang_kunlun/kernels/sgl_kernel_kunlun/top_k.py)
- [`test/test_kunlun_kimi_gate.py`](https://github.com/QIW9/sglang-kunlun/blob/c9fde2227c5d804ba3394060e0421a637d3164a6/test/test_kunlun_kimi_gate.py)

### Test environment and commands · 测试环境与命令

TencentOS Server 3.2，双卡 P800 OAM，驱动 5.0.21.43。Python 3.10.22，SGLang 0.5.14，PyTorch 2.9.0+cu128 经 torch_xmlir 适配，kunlun_ops 0.1.204，xspeedgate_ops 1.4.0，XCCL 3.1.8.1。

以下命令假设 `origin` 指向该 fork，已配置昆仑运行时和插件，工作区干净。

```bash
git fetch origin fix/kunlun-moe-topk-stubs fix/kunlun-kimi-router
git switch --detach origin/fix/kunlun-kimi-router
pre-commit run --from-ref origin/fix/kunlun-moe-topk-stubs --to-ref HEAD
pytest -q test/test_kunlun_kimi_gate.py
pytest -q test
```

### Validation results · 验证结果

该分支在 P800 环境运行 `pytest -q test`，46 项通过。独立的 PyTorch 2.9.0 CPU 环境中，9 项通过，37 项因设备或可选依赖要求跳过。

- 原实现 13 项全部失败，修复后均通过。12 组非空输入覆盖 top-k 为 4 或 8、两种归一化设置和三种缩放组合，另测空输入。
- 对每组逐项比较 INT32 专家编号和 FP32 权重，数值容差为 `rtol=1e-4`、`atol=1e-6`。

### Compatibility and limits · 兼容性与验证边界

验证了单组 384 专家的上层路由和专用算子。没有加载完整 Kimi K2 权重，也没有验证其分布式专家通信。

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
