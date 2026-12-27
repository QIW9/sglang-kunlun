<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# [Bugfix][Attention][Kernel] 昆仑 MLA 缓存写入使用本地层号，避免改写相邻层或越界

## PR Description · 变更说明

[对应的 Issue 描述与复现步骤](https://github.com/QIW9/sglang-kunlun/blob/docs/p800-bugfixes/docs/p800-fixes/B28/issue.zh-CN.md) · [`d50d075`](https://github.com/QIW9/sglang-kunlun/commit/d50d0753f9282c536436d4c6db15c8bbb29db1e0) · [`fix/kunlun-mla-pool-init...fix/kunlun-mla-local-layer`](https://github.com/QIW9/sglang-kunlun/compare/fix/kunlun-mla-pool-init...fix/kunlun-mla-local-layer)

本次改动以 [`fix/kunlun-mla-pool-init`](https://github.com/QIW9/sglang-kunlun/tree/0031e48cc00f9e773b3c3bea2a4d89d976d4f434) 为基线。分开提交时请先合入该分支包含的前置修复。

<!-- FIX #xxxx -->
<!-- 提交到目标仓库时，请用已分配的正式 Issue 编号替换上方占位并移除注释。 -->

### Problem and impact · 问题与影响

普通 MLA 池在每个流水线阶段只分配本地层的缓存。读取时 SGLang 会扣除 start_layer，但昆仑写入时直接用全局层号索引本地列表。一个只管理全局第 1、2 层的池写入第 1 层时，算子拿到第 2 层的缓冲区，调用正常返回。写入第 2 层时则触发 `IndexError: list index out of range`。

槽位属于 token 维度。即使所有槽位均合法，错误的层号仍会让后续读取看到旧值。

### Implementation · 修复方案

在调用 `set_mla_kv_buffer_triton` 前用 `layer_id - self.start_layer` 选择当前阶段的缓存，与父类 get_key_buffer 的映射一致。数据类型、输入展开和槽位顺序保持不变。

- [`sglang_kunlun/hooks/mem_cache/kunlun_pools.py`](https://github.com/QIW9/sglang-kunlun/blob/d50d0753f9282c536436d4c6db15c8bbb29db1e0/sglang_kunlun/hooks/mem_cache/kunlun_pools.py)
- [`test/test_kunlun_mla_init.py`](https://github.com/QIW9/sglang-kunlun/blob/d50d0753f9282c536436d4c6db15c8bbb29db1e0/test/test_kunlun_mla_init.py)

### Test environment and commands · 测试环境与命令

TencentOS Server 3.2，双卡 P800 OAM，驱动 5.0.21.43。Python 3.10.22，SGLang 0.5.14，PyTorch 2.9.0+cu128 经 torch_xmlir 适配，kunlun_ops 0.1.204，xspeedgate_ops 1.4.0，XCCL 3.1.8.1。

以下命令假设 `origin` 指向该 fork，已配置昆仑运行时和插件，工作区干净。

```bash
git fetch origin fix/kunlun-mla-pool-init fix/kunlun-mla-local-layer
git switch --detach origin/fix/kunlun-mla-local-layer
pre-commit run --from-ref origin/fix/kunlun-mla-pool-init --to-ref HEAD
pytest -q test/test_kunlun_mla_init.py
pytest -q test
```

### Validation results · 验证结果

该分支在 P800 环境运行 `pytest -q test`，22 项通过。独立的 PyTorch 2.9.0 CPU 环境中，11 项通过，11 项因设备或可选依赖要求跳过。

新增 7 项回归在修复前 6 项失败、1 项通过，修复后 7 项全部通过。3 项用模拟算子记录传入的缓冲区。4 项在 P800 上覆盖首层和末层的 BF16、FP16 写入，逐值检查两个形状为 (384, 1, 576) 的缓冲区。修复前两种精度下首层均有 1710 个元素未按预期更新，末层均越界。

### Compatibility and limits · 兼容性与验证边界

验证采用单进程构造的非零起始层池。没有运行跨节点流水线或完整 DeepSeek 模型。此次改动仅修正普通 MLA 池的写入目标，不涉及 DSA 索引、注意力预热或跨进程传输。

---

## Checklist (Required) · 必填检查清单

- [x] 所有变更文件已通过 [`pre-commit`](https://github.com/baidu-baige/sglang-kunlun/blob/main/CONTRIBUTING.md) 检查。
- [x] 使用 `git commit -s` 签署提交。
- [x] PR 标题已使用下列分类前缀。

---

## PR Type · 变更类型

- `[Bugfix]` – 缺陷修复
- `[Attention]` – 注意力后端和 KV 缓存访问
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
