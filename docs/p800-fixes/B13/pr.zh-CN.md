<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# [Bugfix][Kernel][Attention] 跨层共享 KV 的预填充直接读取已写入的分页缓存

## PR Description · 变更说明

[对应的 Issue 描述与复现步骤](https://github.com/QIW9/sglang-kunlun/blob/docs/p800-bugfixes/docs/p800-fixes/B13/issue.zh-CN.md) · [`c57860f`](https://github.com/QIW9/sglang-kunlun/commit/c57860f8c269e0ac640787774ab8c2248682e5b4) · [`fix/kunlun-prefill-causality...fix/kunlun-shared-kv-prefill`](https://github.com/QIW9/sglang-kunlun/compare/fix/kunlun-prefill-causality...fix/kunlun-shared-kv-prefill)

本次改动以 [`fix/kunlun-prefill-causality`](https://github.com/QIW9/sglang-kunlun/tree/17781e120407bd6f169657652243475038477718) 为基线。分开提交时请先合入该分支包含的前置修复。

<!-- FIX #xxxx -->
<!-- 提交到目标仓库时，请用已分配的正式 Issue 编号替换上方占位并移除注释。 -->

### Problem and impact · 问题与影响

当另一层已写入 KV，本层只传 Q，`k=v=None` 且 `save_kv_cache=False`。`KunlunAttentionBackend.forward_extend` 在选择读取路径前对空 K 调用 `contiguous()`，触发 `AttributeError`。首块和已有 128 个前缀 token 两种情况都会失败。

上游 RadixAttention 支持跨层复用 K/V。Gemma3n 的共享层把 K 和 V 都设为 None，前一层负责写入物理页。

### Implementation · 修复方案

先判断 K 是否缺失以及原始 Q、KV 总长度是否不同。共享层或命中前缀时读取物理页。只在需要直接传入原始张量时执行连续化、变形及 V 补齐。复用 B3 对因果可见性的处理。

- [`sglang_kunlun/hooks/layers/attention/kunlun_backend.py`](https://github.com/QIW9/sglang-kunlun/blob/c57860f8c269e0ac640787774ab8c2248682e5b4/sglang_kunlun/hooks/layers/attention/kunlun_backend.py)
- [`test/test_kunlun_prefill_causality.py`](https://github.com/QIW9/sglang-kunlun/blob/c57860f8c269e0ac640787774ab8c2248682e5b4/test/test_kunlun_prefill_causality.py)

### Test environment and commands · 测试环境与命令

TencentOS Server 3.2，双卡 P800 OAM，驱动 5.0.21.43。Python 3.10.22，SGLang 0.5.14，PyTorch 2.9.0+cu128 经 torch_xmlir 适配，kunlun_ops 0.1.204，xspeedgate_ops 1.4.0，XCCL 3.1.8.1。

以下命令假设 `origin` 指向该 fork，已配置昆仑运行时和插件，工作区干净。

```bash
git fetch origin fix/kunlun-prefill-causality fix/kunlun-shared-kv-prefill
git switch --detach origin/fix/kunlun-shared-kv-prefill
pre-commit run --from-ref origin/fix/kunlun-prefill-causality --to-ref HEAD
pytest -q test/test_kunlun_prefill_causality.py
pytest -q test
```

### Validation results · 验证结果

该分支在 P800 环境运行 `pytest -q test`，13 项通过。独立的 PyTorch 2.9.0 CPU 环境中，1 项通过，12 项因设备或可选依赖要求跳过。

- 2 个新增共享用例原先均在 `k.contiguous()` 抛出异常。修复后无前缀与 128 个前缀 token 的输出均符合解析预期，绝对和相对容差均为 0.002。
- 包括普通解码器、共享层、仅编码器和交叉注意力在内的 8 个设备算子用例全部通过。

### Compatibility and limits · 兼容性与验证边界

基于 `fix/kunlun-prefill-causality`。验证的是已写入分页缓存下的普通 MHA 接口。未启动完整 Gemma3n 模型，也未将该结果推广到 MLA 或所有滑动窗口布局。

---

## Checklist (Required) · 必填检查清单

- [x] 所有变更文件已通过 [`pre-commit`](https://github.com/baidu-baige/sglang-kunlun/blob/main/CONTRIBUTING.md) 检查。
- [x] 使用 `git commit -s` 签署提交。
- [x] PR 标题已使用下列分类前缀。

---

## PR Type · 变更类型

- `[Bugfix]` – 缺陷修复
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
