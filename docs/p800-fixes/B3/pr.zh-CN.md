<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# [Bugfix][Kernel][Attention] 让两条预填充路径遵循注意力层的因果设置

## PR Description · 变更说明

[对应的 Issue 描述与复现步骤](https://github.com/QIW9/sglang-kunlun/blob/docs/p800-bugfixes/docs/p800-fixes/B3/issue.zh-CN.md) · [`17781e1`](https://github.com/QIW9/sglang-kunlun/commit/17781e120407bd6f169657652243475038477718) · [`main...fix/kunlun-prefill-causality`](https://github.com/QIW9/sglang-kunlun/compare/main...fix/kunlun-prefill-causality)

<!-- FIX #xxxx -->
<!-- 提交到目标仓库时，请用已分配的正式 Issue 编号替换上方占位并移除注释。 -->

### Problem and impact · 问题与影响

HTTP 返回 200，但同一输入会随分块和批次改变输出。Qwen3-0.6B 的 512 token 样例预期 `[59604, 151645]`，分块 256 时串行多出句号，并发只得到 `[151645]`。启用 Radix 时，22 个样例各跑串行和并发，44 条中只有 30 条完全一致。

判定依据是含 EOS 的完整 token ID 序列。并发调度会影响具体出错位置，下面的算子测试提供了不依赖调度的断言。

### Implementation · 修复方案

两次 `prefill_attention` 调用都传入已有的 `causal`，保留页表、长度元数据和窗口参数。测试用零注意力分数和只在末行非零的 V，直接测出未来 token 是否可见。文件原有的格式及未使用变量清理单独放在 `2ca3733`，功能变更见后一个提交。

- [`sglang_kunlun/hooks/layers/attention/kunlun_backend.py`](https://github.com/QIW9/sglang-kunlun/blob/17781e120407bd6f169657652243475038477718/sglang_kunlun/hooks/layers/attention/kunlun_backend.py)
- [`test/test_kunlun_prefill_causality.py`](https://github.com/QIW9/sglang-kunlun/blob/17781e120407bd6f169657652243475038477718/test/test_kunlun_prefill_causality.py)

### Test environment and commands · 测试环境与命令

TencentOS Server 3.2，双卡 P800 OAM，驱动 5.0.21.43。Python 3.10.22，SGLang 0.5.14，PyTorch 2.9.0+cu128 经 torch_xmlir 适配，kunlun_ops 0.1.204，xspeedgate_ops 1.4.0，XCCL 3.1.8.1。

以下命令假设 `origin` 指向该 fork，已配置昆仑运行时和插件，工作区干净。

```bash
git fetch origin main fix/kunlun-prefill-causality
git switch --detach origin/fix/kunlun-prefill-causality
pre-commit run --from-ref origin/main --to-ref HEAD
pytest -q test/test_kunlun_prefill_causality.py
pytest -q test
```

### Validation results · 验证结果

该分支在 P800 环境运行 `pytest -q test`，11 项通过。独立的 PyTorch 2.9.0 CPU 环境中，1 项通过，10 项因设备或可选依赖要求跳过。

- 算子测试从 3 失败、3 通过恢复到 6 通过，覆盖有无 128 token 前缀，以及解码器、编码器和交叉注意力。
- 端到端复测同时使用 B2。Qwen3-0.6B 分块 256 从 35/44 到 44/44，Radix 从 30/44 到 44/44，长输入自然停止拼批从 45/57 到 57/57。4 个普通和 4 个流式单请求都匹配参考。
- Qwen3-4B 分块从 41/44 到 44/44。Qwen2.5-0.5B-Instruct 从 40/44 到 42/44，与设备上分块 8192 的对照逐条一致，44/44。

### Compatibility and limits · 兼容性与验证边界

Qwen2.5 的 `Once upon a time` 在串行和并发下均与 FP32 CPU 参考有差异，设备对照也有相同差异。编码器与交叉注意力只验证算子行为。未改变 MLA 或推测解码的调用。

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
