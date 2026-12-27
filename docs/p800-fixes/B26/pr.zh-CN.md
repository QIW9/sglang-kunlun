<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# [Bugfix][Kernel] 为昆仑实现 Gemma RMSNorm 和带残差的原地归一化

## PR Description · 变更说明

[对应的 Issue 描述与复现步骤](https://github.com/QIW9/sglang-kunlun/blob/docs/p800-bugfixes/docs/p800-fixes/B26/issue.zh-CN.md) · [`130355d`](https://github.com/QIW9/sglang-kunlun/commit/130355d134d3c6e70d11b1388fa257a876ca4ed2) · [`fix/kunlun-sgl-kernel-activation-exports...fix/kunlun-gemma-rmsnorm`](https://github.com/QIW9/sglang-kunlun/compare/fix/kunlun-sgl-kernel-activation-exports...fix/kunlun-gemma-rmsnorm)

本次改动以 [`fix/kunlun-sgl-kernel-activation-exports`](https://github.com/QIW9/sglang-kunlun/tree/48e36458a976ad3895748a6d138fce9fc1cb52ce) 为基线。分开提交时请先合入该分支包含的前置修复。

<!-- FIX #xxxx -->
<!-- 提交到目标仓库时，请用已分配的正式 Issue 编号替换上方占位并移除注释。 -->

### Problem and impact · 问题与影响

在 P800 上预热缩小层数和专家数的 Qwen3-Next 配置时，第一处 Gemma 归一化调用抛出 `NotImplementedError`。插件只绑定了普通 RMSNorm。分别调用 `sgl_kernel` 和 `sgl_kernel.elementwise` 发现，两条路径中的 `gemma_rmsnorm` 和 `gemma_fused_add_rmsnorm` 都落入了占位实现。

Gemma 的权重相对 1 表示偏移量。直接复用普通 RMSNorm 的缩放规则会改变输出，残差路径还需保留后续层将要读取的加法结果。

### Implementation · 修复方案

在两个模块注册相同的适配函数。将原始 weight 交给内部已执行加一操作的 `kunlun_ops.gemma_rmsnorm`。FP16 残差路径调用 `gemma_add_rmsnorm` 同时写入两个缓冲区。BF16 先执行 `residual.add_(x)`，再把归一化结果写入 x。空输入直接返回。

- [`sglang_kunlun/bootstrap/sgl_kernel_stub.py`](https://github.com/QIW9/sglang-kunlun/blob/130355d134d3c6e70d11b1388fa257a876ca4ed2/sglang_kunlun/bootstrap/sgl_kernel_stub.py)
- [`sglang_kunlun/kernels/sgl_kernel_kunlun/layernorm.py`](https://github.com/QIW9/sglang-kunlun/blob/130355d134d3c6e70d11b1388fa257a876ca4ed2/sglang_kunlun/kernels/sgl_kernel_kunlun/layernorm.py)
- [`test/test_kunlun_gemma_norm.py`](https://github.com/QIW9/sglang-kunlun/blob/130355d134d3c6e70d11b1388fa257a876ca4ed2/test/test_kunlun_gemma_norm.py)

### Test environment and commands · 测试环境与命令

TencentOS Server 3.2，双卡 P800 OAM，驱动 5.0.21.43。Python 3.10.22，SGLang 0.5.14，PyTorch 2.9.0+cu128 经 torch_xmlir 适配，kunlun_ops 0.1.204，xspeedgate_ops 1.4.0，XCCL 3.1.8.1。

以下命令假设 `origin` 指向该 fork，已配置昆仑运行时和插件，工作区干净。

```bash
git fetch origin fix/kunlun-sgl-kernel-activation-exports fix/kunlun-gemma-rmsnorm
git switch --detach origin/fix/kunlun-gemma-rmsnorm
pre-commit run --from-ref origin/fix/kunlun-sgl-kernel-activation-exports --to-ref HEAD
pytest -q test/test_kunlun_gemma_norm.py
pytest -q test
```

### Validation results · 验证结果

该分支在 P800 环境运行 `pytest -q test`，75 项通过。独立的 PyTorch 2.9.0 CPU 环境中，6 项通过，69 项因设备或可选依赖要求跳过。

专项测试从 8 项失败变为 8 项通过。残差要求逐元素相等，输出对照 FP32 参考计算，FP16 的相对和绝对容差均为 0.002，BF16 均为 0.01。直接使用 BF16 融合算子时有 863/8192 个残差元素与 PyTorch 加法不同，最大绝对差为 0.03125。拆开加法后差异消失。

### Compatibility and limits · 兼容性与验证边界

本次验证覆盖两个入口的归一化和残差写回。缩小的 Qwen3-Next 配置已通过该调用，随后在 GDN 的 `fused_qkvzba_split_reshape_cat` 缺少兼容 Triton 后端。完整模型推理仍待验证。

---

## Checklist (Required) · 必填检查清单

- [x] 所有变更文件已通过 [`pre-commit`](https://github.com/baidu-baige/sglang-kunlun/blob/main/CONTRIBUTING.md) 检查。
- [x] 使用 `git commit -s` 签署提交。
- [x] PR 标题已使用下列分类前缀。

---

## PR Type · 变更类型

- `[Bugfix]` – 缺陷修复
- `[Kernel]` – 内核适配和算子实现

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
