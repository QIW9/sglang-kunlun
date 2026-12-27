<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# [Bugfix][Kernel][Platform] 为 sgl_kernel 两个命名空间绑定激活算子

## PR Description · 变更说明

[对应的 Issue 描述与复现步骤](https://github.com/QIW9/sglang-kunlun/blob/docs/p800-bugfixes/docs/p800-fixes/B25/issue.zh-CN.md) · [`48e3645`](https://github.com/QIW9/sglang-kunlun/commit/48e36458a976ad3895748a6d138fce9fc1cb52ce) · [`fix/kunlun-gelu-relu-activations...fix/kunlun-sgl-kernel-activation-exports`](https://github.com/QIW9/sglang-kunlun/compare/fix/kunlun-gelu-relu-activations...fix/kunlun-sgl-kernel-activation-exports)

本次改动以 [`fix/kunlun-gelu-relu-activations`](https://github.com/QIW9/sglang-kunlun/tree/10c6a5be2c6f336c9b7d8e087da1620fa530b2f3) 为基线。分开提交时请先合入该分支包含的前置修复。

<!-- FIX #xxxx -->
<!-- 提交到目标仓库时，请用已分配的正式 Issue 编号替换上方占位并移除注释。 -->

### Problem and impact · 问题与影响

B23 已覆盖 JIT 路径。直接从 `sgl_kernel` 或 `sgl_kernel.elementwise` 取出的三个符号仍是占位对象。导入成功后第一次调用即抛出 NotImplementedError。

SGLang 0.5.14 的 XPU 激活分支直接导入两种门控 GELU。平方 ReLU 作为直接兼容调用单独验证。

### Implementation · 修复方案

为两个命名空间绑定轻量包装函数，在首次调用时导入现有实现，保证 MoE 算子结构先完成注册。保留原有 SiLU 和归一化入口。

- [`sglang_kunlun/bootstrap/sgl_kernel_stub.py`](https://github.com/QIW9/sglang-kunlun/blob/48e36458a976ad3895748a6d138fce9fc1cb52ce/sglang_kunlun/bootstrap/sgl_kernel_stub.py)
- [`sglang_kunlun/kernels/sgl_kernel_kunlun/elementwise.py`](https://github.com/QIW9/sglang-kunlun/blob/48e36458a976ad3895748a6d138fce9fc1cb52ce/sglang_kunlun/kernels/sgl_kernel_kunlun/elementwise.py)
- [`test/test_kunlun_activation_exports.py`](https://github.com/QIW9/sglang-kunlun/blob/48e36458a976ad3895748a6d138fce9fc1cb52ce/test/test_kunlun_activation_exports.py)

### Test environment and commands · 测试环境与命令

TencentOS Server 3.2，双卡 P800 OAM，驱动 5.0.21.43。Python 3.10.22，SGLang 0.5.14，PyTorch 2.9.0+cu128 经 torch_xmlir 适配，kunlun_ops 0.1.204，xspeedgate_ops 1.4.0，XCCL 3.1.8.1。

以下命令假设 `origin` 指向该 fork，已配置昆仑运行时和插件，工作区干净。

```bash
git fetch origin fix/kunlun-gelu-relu-activations fix/kunlun-sgl-kernel-activation-exports
git switch --detach origin/fix/kunlun-sgl-kernel-activation-exports
pre-commit run --from-ref origin/fix/kunlun-gelu-relu-activations --to-ref HEAD
pytest -q test/test_kunlun_activation_exports.py
pytest -q test
```

### Validation results · 验证结果

该分支在 P800 环境运行 `pytest -q test`，67 项通过。独立的 PyTorch 2.9.0 CPU 环境中，6 项通过，61 项因设备或可选依赖要求跳过。

基线 6 项均抛出 NotImplementedError，修复后 6 项全过。集成分支还在干净进程中启动双卡随机 Qwen3MoE 服务，24/24 条输出与 B24 对照相同。

### Compatibility and limits · 兼容性与验证边界

本次验证的是公开的 Python 兼容入口与插件启动。未验证第三方二进制扩展。随机 MoE 的一致性只针对同一设备上的前后版本。

---

## Checklist (Required) · 必填检查清单

- [x] 所有变更文件已通过 [`pre-commit`](https://github.com/baidu-baige/sglang-kunlun/blob/main/CONTRIBUTING.md) 检查。
- [x] 使用 `git commit -s` 签署提交。
- [x] PR 标题已使用下列分类前缀。

---

## PR Type · 变更类型

- `[Bugfix]` – 缺陷修复
- `[Kernel]` – 内核适配和算子实现
- `[Platform]` – 平台启动及集成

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
