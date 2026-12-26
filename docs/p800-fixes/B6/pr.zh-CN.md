<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# [Bugfix][Kernel][Attention] 按实际跨页行数分配解码页

## PR Description · 变更说明

[对应的 Issue 描述与复现步骤](https://github.com/QIW9/sglang-kunlun/blob/docs/p800-bugfixes/docs/p800-fixes/B6/issue.zh-CN.md) · [`363f42c`](https://github.com/QIW9/sglang-kunlun/commit/363f42cb4ced26c360ee8abc10a733d0d71cfbd2) · [`main...fix/kunlun-decode-page-tail`](https://github.com/QIW9/sglang-kunlun/compare/main...fix/kunlun-decode-page-tail)

<!-- FIX #xxxx -->
<!-- 提交到目标仓库时，请用已分配的正式 Issue 编号替换上方占位并移除注释。 -->

### Problem and impact · 问题与影响

9 条请求同时解码，6 条需要新页。分配器把内核补齐到 16 行的读取需求当作最低可用容量，两卡均报 `Decode out of memory`，连接断开。此时日志仍显示 1920 个可用 token，按每页 128 个 token 计算还有 15 页。

可用容量与算子的读取宽度是两个量。对 9 行向上取二次幂得到 16，跨页条件只命中 6 行。

### Implementation · 修复方案

先按 CPU 端序列长度计算所需页数，必要时合并已释放的页。空闲页足以覆盖补齐宽度时仍走原算子。尾部不足补齐宽度时，按批次顺序将新页首地址写到跨页行，返回 int64 槽号。

- [`sglang_kunlun/hooks/mem_cache/kunlun_allocator.py`](https://github.com/QIW9/sglang-kunlun/blob/363f42cb4ced26c360ee8abc10a733d0d71cfbd2/sglang_kunlun/hooks/mem_cache/kunlun_allocator.py)
- [`test/test_kunlun_decode_allocator.py`](https://github.com/QIW9/sglang-kunlun/blob/363f42cb4ced26c360ee8abc10a733d0d71cfbd2/test/test_kunlun_decode_allocator.py)

### Test environment and commands · 测试环境与命令

TencentOS Server 3.2，双卡 P800 OAM，驱动 5.0.21.43。Python 3.10.22，SGLang 0.5.14，PyTorch 2.9.0+cu128 经 torch_xmlir 适配，kunlun_ops 0.1.204，xspeedgate_ops 1.4.0，XCCL 3.1.8.1。

以下命令假设 `origin` 指向该 fork，已配置昆仑运行时和插件，工作区干净。

```bash
git fetch origin main fix/kunlun-decode-page-tail
git switch --detach origin/fix/kunlun-decode-page-tail
pre-commit run --from-ref origin/main --to-ref HEAD
pytest -q test/test_kunlun_decode_allocator.py
pytest -q test
```

### Validation results · 验证结果

该分支在 P800 环境运行 `pytest -q test`，11 项通过。独立的 PyTorch 2.9.0 CPU 环境中，7 项通过，4 项因设备或可选依赖要求跳过。

- `pytest -q test/test_kunlun_decode_allocator.py` 的 6 个用例通过，涵盖确实不足、无需新页、已释放页和强制 Torch 路径。
- P800 上对照 2530 组分配和释放，页大小覆盖 16、32、64、128、256。
- Qwen3-0.6B TP2 小池与大池的输出 ID 逐个一致，跨页请求 36/36，压力请求 222/222。交替负载 380/380、常规请求 44/44 与 CPU 参考一致。

### Compatibility and limits · 兼容性与验证边界

保留原内核的补齐约束和真实耗尽时的返回值。该修改只涉及解码分配。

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
