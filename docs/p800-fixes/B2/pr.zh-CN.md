<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# [Bugfix][Kernel][Attention] 统一 Kunlun MHA 分页缓存布局并按槽位卸载

## PR Description · 变更说明

[对应的 Issue 描述与复现步骤](https://github.com/QIW9/sglang-kunlun/blob/docs/p800-bugfixes/docs/p800-fixes/B2/issue.zh-CN.md) · [`48eea54`](https://github.com/QIW9/sglang-kunlun/commit/48eea544d7a12d82e0cea78066994c4c489b9974) · [`main...fix/kunlun-paged-kv-layout`](https://github.com/QIW9/sglang-kunlun/compare/main...fix/kunlun-paged-kv-layout)

与上游 [Issue #36](https://github.com/baidu-baige/sglang-kunlun/issues/36) 中第二项相关。本次仅覆盖下述布局和卸载问题。

<!-- FIX #xxxx -->
<!-- 提交到目标仓库时，请用已分配的正式 Issue 编号替换上方占位并移除注释。 -->

### Problem and impact · 问题与影响

Qwen3-0.6B 双卡加载完成后，两端在第一次 forward 时报 `Tensor key_cache has wrong dim! Expected 4`。等维 K/V 被分配为三维，而写入和分页读取要求四维。现有异维缓存按 token 展平后还会混淆头和页内偏移，分配器传入 `mamba_indices` 时卸载直接抛出 TypeError。

同一进程的分配器通过关键字参数调用 MHA 的卸载接口。修正布局时必须同时核对该签名和非连续槽位的映射。

### Implementation · 修复方案

统一分配 `[页, 头, 页内偏移, 维度]` 的张量，向上取整保留不足一页的尾部。按物理页报告字节数，用页号和偏移定位逻辑槽。接收分配器传入的可选参数，保留原有的分层分块格式。

- [`sglang_kunlun/hooks/mem_cache/kunlun_pools.py`](https://github.com/QIW9/sglang-kunlun/blob/48eea544d7a12d82e0cea78066994c4c489b9974/sglang_kunlun/hooks/mem_cache/kunlun_pools.py)
- [`test/test_kunlun_paged_kv.py`](https://github.com/QIW9/sglang-kunlun/blob/48eea544d7a12d82e0cea78066994c4c489b9974/test/test_kunlun_paged_kv.py)

### Test environment and commands · 测试环境与命令

TencentOS Server 3.2，双卡 P800 OAM，驱动 5.0.21.43。Python 3.10.22，SGLang 0.5.14，PyTorch 2.9.0+cu128 经 torch_xmlir 适配，kunlun_ops 0.1.204，xspeedgate_ops 1.4.0，XCCL 3.1.8.1。

以下命令假设 `origin` 指向该 fork，已配置昆仑运行时和插件，工作区干净。

```bash
git fetch origin main fix/kunlun-paged-kv-layout
git switch --detach origin/fix/kunlun-paged-kv-layout
pre-commit run --from-ref origin/main --to-ref HEAD
pytest -q test/test_kunlun_paged_kv.py
pytest -q test
```

### Validation results · 验证结果

该分支在两张 P800 上分别运行 `pytest -q test`，每张卡均为 **11/11 通过、0 失败、0 跳过**。卡 0 和卡 1 使用独立进程、单卡可见设备分别复测，结果一致。

独立的 PyTorch 2.9.0 CPU 环境中，基础 CI 依赖配置为 5 项通过、6 项跳过。补齐软件依赖后为 7 项通过、4 项跳过。剩余跳过项要求真实 Kunlun 运行时和设备算子，因此不能由纯 CPU 环境替代。P800 是本次完整测试的验收环境。

- `pytest -q test/test_kunlun_paged_kv.py` 在每张 P800 上均通过 4 个 CPU 布局用例和 2 个真实算子用例。覆盖两层、非连续槽位、跨页、CPU 卸载、倒序回填和保留页。
- TP2 显式入口、默认后端启用图、页大小 1 和 256 四组均就绪，每组 44/44 个输出与 CPU 参考的完整 token ID 一致。
- P800 卡 0 和卡 1 的完整分支测试日志均记录为 `11 passed`，没有使用跳过标记掩盖设备测试。

### Compatibility and limits · 兼容性与验证边界

仅覆盖 MHA/GQA 缓存及其卸载接口。未运行完整 HiCache 或跨进程 PD 传输。K/V 宽度差不等于 64 的填充问题由 B7 单独处理。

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
