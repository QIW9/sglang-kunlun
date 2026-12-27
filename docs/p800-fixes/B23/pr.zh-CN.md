<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# [Bugfix][Kernel][MoE] 在昆仑上实现两种门控 GELU 和平方 ReLU

## PR Description · 变更说明

[对应的 Issue 描述与复现步骤](https://github.com/QIW9/sglang-kunlun/blob/docs/p800-bugfixes/docs/p800-fixes/B23/issue.zh-CN.md) · [`10c6a5b`](https://github.com/QIW9/sglang-kunlun/commit/10c6a5be2c6f336c9b7d8e087da1620fa530b2f3) · [`fix/kunlun-moe-filtered-swiglu...fix/kunlun-gelu-relu-activations`](https://github.com/QIW9/sglang-kunlun/compare/fix/kunlun-moe-filtered-swiglu...fix/kunlun-gelu-relu-activations)

本次改动以 [`fix/kunlun-moe-filtered-swiglu`](https://github.com/QIW9/sglang-kunlun/tree/f483784ab175e40e397673edc07106c2641f8410) 为基线。分开提交时请先合入该分支包含的前置修复。

<!-- FIX #xxxx -->
<!-- 提交到目标仓库时，请用已分配的正式 Issue 编号替换上方占位并移除注释。 -->

### Problem and impact · 问题与影响

插件已替换 SiLU，但 `sglang.jit_kernel.activation` 内另三个入口仍调用原 JIT。这个环境在第一次 GELU 调用时进入 CUDA 构建链，编译失败，激活层无法返回结果。

复查构建日志可见 nvcc 拒绝当前主机编译器。具体报错随工具链变化，检查是否进入了 CUDA 编译流程更容易定位原因。

### Implementation · 修复方案

注册三个 JIT 替换。先用 FP32 计算 GELU 与另一半的乘积或正半轴平方，再恢复输入类型。过滤行复用 B22 的写回规则。

- [`sglang_kunlun/kernels/kernel_ops.py`](https://github.com/QIW9/sglang-kunlun/blob/10c6a5be2c6f336c9b7d8e087da1620fa530b2f3/sglang_kunlun/kernels/kernel_ops.py)
- [`test/test_kunlun_gelu_relu.py`](https://github.com/QIW9/sglang-kunlun/blob/10c6a5be2c6f336c9b7d8e087da1620fa530b2f3/test/test_kunlun_gelu_relu.py)

### Test environment and commands · 测试环境与命令

TencentOS Server 3.2，双卡 P800 OAM，驱动 5.0.21.43。Python 3.10.22，SGLang 0.5.14，PyTorch 2.9.0+cu128 经 torch_xmlir 适配，kunlun_ops 0.1.204，xspeedgate_ops 1.4.0，XCCL 3.1.8.1。

以下命令假设 `origin` 指向该 fork，已配置昆仑运行时和插件，工作区干净。

```bash
git fetch origin fix/kunlun-moe-filtered-swiglu fix/kunlun-gelu-relu-activations
git switch --detach origin/fix/kunlun-gelu-relu-activations
pre-commit run --from-ref origin/fix/kunlun-moe-filtered-swiglu --to-ref HEAD
pytest -q test/test_kunlun_gelu_relu.py
pytest -q test
```

### Validation results · 验证结果

该分支在 P800 环境运行 `pytest -q test`，61 项通过。独立的 PyTorch 2.9.0 CPU 环境中，6 项通过，55 项因设备或可选依赖要求跳过。

独立基线复测在 18 项失败后停止。修复后 27 组激活测试和 4 组专家过滤测试通过。P800 上同时检查 JIT 接口和 SGLang 层调用。

### Compatibility and limits · 兼容性与验证边界

此分支处理 JIT 入口。直接导入 sgl_kernel 的兼容入口另见 B25。未测完整使用 GELU 的大型模型。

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
