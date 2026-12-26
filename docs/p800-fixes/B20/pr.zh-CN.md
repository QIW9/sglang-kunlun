<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# [Bugfix][Kernel][Attention] 为混合批次和分段预填充保留完整 KV 长度

## PR Description · 变更说明

[对应的 Issue 描述与复现步骤](https://github.com/QIW9/sglang-kunlun/blob/docs/p800-bugfixes/docs/p800-fixes/B20/issue.zh-CN.md) · [`9557b94`](https://github.com/QIW9/sglang-kunlun/commit/9557b94446119a8316a4442588ca0852ca18a91a) · [`fix/kunlun-shared-kv-prefill...fix/kunlun-mixed-batch-metadata`](https://github.com/QIW9/sglang-kunlun/compare/fix/kunlun-shared-kv-prefill...fix/kunlun-mixed-batch-metadata)

本次改动以 [`fix/kunlun-shared-kv-prefill`](https://github.com/QIW9/sglang-kunlun/tree/c57860f8c269e0ac640787774ab8c2248682e5b4) 为基线。分开提交时请先合入该分支包含的前置修复。

<!-- FIX #xxxx -->
<!-- 提交到目标仓库时，请用已分配的正式 Issue 编号替换上方占位并移除注释。 -->

### Problem and impact · 问题与影响

`MIXED` 和 `SPLIT_PREFILL` 进入预填充分支，但仅 `EXTEND` 填充昆仑所需的累计长度。内核选择逻辑遇到空的 KV 偏移后会使用当前块的 K/V，带前缀的请求可能丢失历史。双卡服务仍能返回 HTTP 200，输出却可能过早偏离或重复。

相同请求起始时间略有变化就会影响混合批次的组成。用固定两行的算子测试隔离调度差异，另用并发生成核实用户可见的影响。

### Implementation · 修复方案

让混合和分段预填充构建与普通预填充相同的 Q 和 KV 偏移，包含 CPU 与设备侧数据。保留 draft extend V2 的推测解码元数据以及原有局部注意力初始化条件。按序列长度决定是否需要读取完整页表。

- [`sglang_kunlun/hooks/layers/attention/kunlun_backend.py`](https://github.com/QIW9/sglang-kunlun/blob/9557b94446119a8316a4442588ca0852ca18a91a/sglang_kunlun/hooks/layers/attention/kunlun_backend.py)
- [`test/test_kunlun_mixed_prefill.py`](https://github.com/QIW9/sglang-kunlun/blob/9557b94446119a8316a4442588ca0852ca18a91a/test/test_kunlun_mixed_prefill.py)

### Test environment and commands · 测试环境与命令

TencentOS Server 3.2，双卡 P800 OAM，驱动 5.0.21.43。Python 3.10.22，SGLang 0.5.14，PyTorch 2.9.0+cu128 经 torch_xmlir 适配，kunlun_ops 0.1.204，xspeedgate_ops 1.4.0，XCCL 3.1.8.1。

以下命令假设 `origin` 指向该 fork，已配置昆仑运行时和插件，工作区干净。

```bash
git fetch origin fix/kunlun-shared-kv-prefill fix/kunlun-mixed-batch-metadata
git switch --detach origin/fix/kunlun-mixed-batch-metadata
pre-commit run --from-ref origin/fix/kunlun-shared-kv-prefill --to-ref HEAD
pytest -q test/test_kunlun_mixed_prefill.py
pytest -q test
```

### Validation results · 验证结果

该分支在 P800 环境运行 `pytest -q test`，19 项通过。独立的 PyTorch 2.9.0 CPU 环境中，1 项通过，18 项因设备或可选依赖要求跳过。

- 原实现 4/6 个新增用例失败，修复后 6/6 通过，覆盖 3 种模式、零前缀和整页前缀，校验真实 P800 注意力输出。
- 双卡并发对照中，开启混合调度时修复前仅 3/21 条与关闭时的完整 token 序列一致，修复后 21/21 一致。常规串行和并发生成另有 44/44 与 CPU 匹配。
- 另一次启用 Radix、保留默认分块预算的运行中，21/21 与对照一致，常规生成 44/44 通过。

### Compatibility and limits · 兼容性与验证边界

整机验证覆盖混合批次，分段预填充只做算子级验证。并发结果限定于 列出的输入、预算和调度组合，启用 Radix 同时强制 256 分块的补充对照单列在验证记录中。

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
