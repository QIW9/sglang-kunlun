<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# [Kernel][Attention] 预填充时复用主机端的序列长度，移除设备回读

## PR Description · 变更说明

[对应的 Issue 描述与复现步骤](https://github.com/QIW9/sglang-kunlun/blob/docs/p800-bugfixes/docs/p800-fixes/O9/issue.zh-CN.md) · [`c86d48c`](https://github.com/QIW9/sglang-kunlun/commit/c86d48c9b1e92f869e3fdc37dc0d5de3ca89d04e) · [`fix/kunlun-mixed-batch-metadata...perf/kunlun-prefill-lengths`](https://github.com/QIW9/sglang-kunlun/compare/fix/kunlun-mixed-batch-metadata...perf/kunlun-prefill-lengths)

本次改动以 [`fix/kunlun-mixed-batch-metadata`](https://github.com/QIW9/sglang-kunlun/tree/9557b94446119a8316a4442588ca0852ca18a91a) 为基线。分开提交时请先合入该分支包含的前置修复。

上游 [PR #34](https://github.com/baidu-baige/sglang-kunlun/pull/34) 讨论过 DeepSeek V4 的长度缓冲区。本次改动作用于通用昆仑注意力后端，按批次复用长度数据。

<!-- FIX #xxxx -->
<!-- 提交到目标仓库时，请用已分配的正式 Issue 编号替换上方占位并移除注释。 -->

### Problem and impact · 问题与影响

调度器已经提供 CPU 侧长度。通用注意力后端仍把长度张量重新包装成张量，重复计算查询偏移，再从设备同步取回已在主机算过的 KV 偏移。每次分块预填充都会支付这部分开销。

测量范围为普通预填充的 init_forward_metadata，含设备累计和与页表准备。每个计时段前后均同步设备，计时段内不强制逐次同步。

### Implementation · 实现方案

按批次计算一次主机 KV 偏移并绑定到两个消费者。复用设备已有的累计和。仅在查询长度不等于 KV 长度时创建额外的主机查询偏移。删除重复计算和不可达的设备回退路径，保留推测解码专用元数据。

- [`sglang_kunlun/hooks/layers/attention/kunlun_backend.py`](https://github.com/QIW9/sglang-kunlun/blob/c86d48c9b1e92f869e3fdc37dc0d5de3ca89d04e/sglang_kunlun/hooks/layers/attention/kunlun_backend.py)
- [`test/test_kunlun_mixed_prefill.py`](https://github.com/QIW9/sglang-kunlun/blob/c86d48c9b1e92f869e3fdc37dc0d5de3ca89d04e/test/test_kunlun_mixed_prefill.py)

### Test environment and commands · 测试环境与命令

TencentOS Server 3.2，双卡 P800 OAM，驱动 5.0.21.43。Python 3.10.22，SGLang 0.5.14，PyTorch 2.9.0+cu128 经 torch_xmlir 适配，kunlun_ops 0.1.204，xspeedgate_ops 1.4.0，XCCL 3.1.8.1。

以下命令假设 `origin` 指向该 fork，已配置昆仑运行时和插件，工作区干净。

```bash
git fetch origin fix/kunlun-mixed-batch-metadata perf/kunlun-prefill-lengths
git switch --detach origin/perf/kunlun-prefill-lengths
pre-commit run --from-ref origin/fix/kunlun-mixed-batch-metadata --to-ref HEAD
pytest -q test/test_kunlun_mixed_prefill.py
pytest -q test
```

### Validation results · 验证结果

该分支在 P800 环境运行 `pytest -q test`，19 项通过。独立的 PyTorch 2.9.0 CPU 环境中，1 项通过，18 项因设备或可选依赖要求跳过。

- 加强 6 项回归，阻止普通路径调用 `Tensor.cpu()`，确认偏移复用、主机位置、INT32 类型及真实注意力输出。原实现 6 项均触发回读，改后全部通过。
- ABBA 测量中 8 组元数据准备耗时下降 26.4% 至 32.2%。
- 双卡混合批次、混合加 Radix、重叠调度各 44/44 常规生成一致，小池 36/36 与大池对照一致。Radix 加 256 分块、混合调度的两轮优化前后对比均为 21/21。

| Batch | Prefix | Before (µs) | After (µs) | Reduction |
| --- | --- | --- | --- | --- |
| 1 | 0 | 223.51 | 153.94 | 31.1% |
| 1 | 1024 | 261.74 | 189.57 | 27.6% |
| 8 | 0 | 238.79 | 167.38 | 29.9% |
| 8 | 1024 | 278.70 | 205.02 | 26.4% |
| 32 | 0 | 240.81 | 168.03 | 30.2% |
| 32 | 1024 | 281.19 | 206.69 | 26.5% |
| 128 | 0 | 250.04 | 169.41 | 32.2% |
| 128 | 1024 | 296.72 | 213.30 | 28.1% |

### Compatibility and limits · 兼容性与验证边界

数据只覆盖元数据准备。带 Radix、256 分块时，开关混合调度有 1/21 条续写不同，优化前后均复现。首次分歧在第 46 个 token，固定相同前缀后 CPU FP32 前两名相差约 0.00667，CPU FP16 同分。未把整机吞吐或全部调度组合等价列为结论。

---

## Checklist (Required) · 必填检查清单

- [x] 所有变更文件已通过 [`pre-commit`](https://github.com/baidu-baige/sglang-kunlun/blob/main/CONTRIBUTING.md) 检查。
- [x] 使用 `git commit -s` 签署提交。
- [x] PR 标题已使用下列分类前缀。

---

## PR Type · 变更类型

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
