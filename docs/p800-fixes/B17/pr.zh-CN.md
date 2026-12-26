<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# [Bugfix][Kernel][MoE] 为非分组 MoE 路由实现原地 softmax 和 sigmoid 选取

## PR Description · 变更说明

[对应的 Issue 描述与复现步骤](https://github.com/QIW9/sglang-kunlun/blob/docs/p800-bugfixes/docs/p800-fixes/B17/issue.zh-CN.md) · [`762f783`](https://github.com/QIW9/sglang-kunlun/commit/762f7835dae2d895403915a7eeafd97235238c49) · [`fix/kunlun-moe-gate-dispatch...fix/kunlun-moe-topk-stubs`](https://github.com/QIW9/sglang-kunlun/compare/fix/kunlun-moe-gate-dispatch...fix/kunlun-moe-topk-stubs)

本次改动以 [`fix/kunlun-moe-gate-dispatch`](https://github.com/QIW9/sglang-kunlun/tree/2f4322f8f22d2c36f44462f96db873085a6eb852) 为基线。分开提交时请先合入该分支包含的前置修复。

<!-- FIX #xxxx -->
<!-- 提交到目标仓库时，请用已分配的正式 Issue 编号替换上方占位并移除注释。 -->

### Problem and impact · 问题与影响

通过 `select_experts` 路由时，插件提供的 `sgl_kernel.topk_softmax` 和 `topk_sigmoid` 仍指向抛出 `NotImplementedError` 的占位函数。双卡随机小型 Qwen3MoE 服务在预热阶段的 softmax 选取处退出。

这两个入口都要求原地填写调用方的权重和编号张量。只从 Python 函数返回新张量会让调用方继续读未初始化的缓冲区。

### Implementation · 修复方案

绑定两个原地 API。对满足形状、类型和连续性条件的无偏置 softmax，使用昆仑普通或归一化 top-k 内核。其余情况使用 PyTorch FP32 运算，支持 softmax 软截断、校正偏置与空批次。对全零概率保护归一化分母。

- [`sglang_kunlun/bootstrap/sgl_kernel_stub.py`](https://github.com/QIW9/sglang-kunlun/blob/762f7835dae2d895403915a7eeafd97235238c49/sglang_kunlun/bootstrap/sgl_kernel_stub.py)
- [`sglang_kunlun/kernels/sgl_kernel_kunlun/top_k.py`](https://github.com/QIW9/sglang-kunlun/blob/762f7835dae2d895403915a7eeafd97235238c49/sglang_kunlun/kernels/sgl_kernel_kunlun/top_k.py)
- [`test/test_kunlun_moe_topk.py`](https://github.com/QIW9/sglang-kunlun/blob/762f7835dae2d895403915a7eeafd97235238c49/test/test_kunlun_moe_topk.py)

### Test environment and commands · 测试环境与命令

TencentOS Server 3.2，双卡 P800 OAM，驱动 5.0.21.43。Python 3.10.22，SGLang 0.5.14，PyTorch 2.9.0+cu128 经 torch_xmlir 适配，kunlun_ops 0.1.204，xspeedgate_ops 1.4.0，XCCL 3.1.8.1。

以下命令假设 `origin` 指向该 fork，已配置昆仑运行时和插件，工作区干净。

```bash
git fetch origin fix/kunlun-moe-gate-dispatch fix/kunlun-moe-topk-stubs
git switch --detach origin/fix/kunlun-moe-topk-stubs
pre-commit run --from-ref origin/fix/kunlun-moe-gate-dispatch --to-ref HEAD
pytest -q test/test_kunlun_moe_topk.py
pytest -q test
```

### Validation results · 验证结果

该分支在 P800 环境运行 `pytest -q test`，33 项通过。独立的 PyTorch 2.9.0 CPU 环境中，9 项通过，24 项因设备或可选依赖要求跳过。

- 新增 23 项在原实现均失败，现全部通过。其中 18 项走 P800 实际路由，覆盖 FP16、BF16、FP32，另 5 项覆盖原地输出、偏置、软截断和边界条件。
- 集成后，随机小模型在 TP2 eager、解码图和分块预填充下均就绪，三组输出两两 24/24 一致。每组包括 12 个长度为 3 至 513 的输入，各做一次单发和拼批。
- 与 FP32 CPU 对照，TP2 每组 18/24 一致，TP1 为 20/24。TP1 与 TP2 为 22/24。保留这些差异，未认定模型级别完全等价。

### Compatibility and limits · 兼容性与验证边界

未验证大型预训练 MoE、专家并行或 DeepEP。数值验收针对独立路由结果，整机测试只证明该小模型能预热和生成。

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
