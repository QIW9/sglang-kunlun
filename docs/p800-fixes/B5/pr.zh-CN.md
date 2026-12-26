<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# [Bugfix][Kernel][Attention] 对齐 FP16 与 BF16 混合缓存的写入和注意力计算精度

## PR Description · 变更说明

[对应的 Issue 描述与复现步骤](https://github.com/QIW9/sglang-kunlun/blob/docs/p800-bugfixes/docs/p800-fixes/B5/issue.zh-CN.md) · [`a82448c`](https://github.com/QIW9/sglang-kunlun/commit/a82448c2ef1fecc5d753829a37ad5d54e91d7c96) · [`integration/p800-core...fix/kunlun-mixed-kv-dtype`](https://github.com/QIW9/sglang-kunlun/compare/integration/p800-core...fix/kunlun-mixed-kv-dtype)

本次改动以 [`integration/p800-core`](https://github.com/QIW9/sglang-kunlun/tree/c63ca664e4bf7d3c26849a24874c94abe7724b86) 为基线。分开提交时请先合入该分支包含的前置修复。

<!-- FIX #xxxx -->
<!-- 提交到目标仓库时，请用已分配的正式 Issue 编号替换上方占位并移除注释。 -->

### Problem and impact · 问题与影响

FP16 模型配 BF16 缓存时，两个 rank 都已分配 bfloat16 缓存，随后写入路径访问不存在的 `enable_int8_kv_cache`。单独绕过此属性后图捕获成功，预热又报 `prefill_attention unimplemented`。反向混合精度的算子测试也会失败。

需要分开检查图捕获时的 KV 写入和首次预热时的直接预填充。后者发生得更晚，可能被第一处异常遮蔽。

### Implementation · 修复方案

半精度写入直接转换到缓存 dtype，不对输入做原地缩放。直接预填充按 Q 的类型转换 K/V，分页路径沿用已写入的缓存。普通预填充和解码在半精度转换后恢复模型输出类型。保留已有显式 INT8 开关，其他不受支持的转换给出类型信息。

- [`sglang_kunlun/hooks/layers/attention/kunlun_backend.py`](https://github.com/QIW9/sglang-kunlun/blob/a82448c2ef1fecc5d753829a37ad5d54e91d7c96/sglang_kunlun/hooks/layers/attention/kunlun_backend.py)
- [`sglang_kunlun/hooks/mem_cache/kunlun_pools.py`](https://github.com/QIW9/sglang-kunlun/blob/a82448c2ef1fecc5d753829a37ad5d54e91d7c96/sglang_kunlun/hooks/mem_cache/kunlun_pools.py)
- [`test/test_kunlun_mixed_kv_dtype.py`](https://github.com/QIW9/sglang-kunlun/blob/a82448c2ef1fecc5d753829a37ad5d54e91d7c96/test/test_kunlun_mixed_kv_dtype.py)

### Test environment and commands · 测试环境与命令

TencentOS Server 3.2，双卡 P800 OAM，驱动 5.0.21.43。Python 3.10.22，SGLang 0.5.14，PyTorch 2.9.0+cu128 经 torch_xmlir 适配，kunlun_ops 0.1.204，xspeedgate_ops 1.4.0，XCCL 3.1.8.1。

以下命令假设 `origin` 指向该 fork，已配置昆仑运行时和插件，工作区干净。

```bash
git fetch origin integration/p800-core fix/kunlun-mixed-kv-dtype
git switch --detach origin/fix/kunlun-mixed-kv-dtype
pre-commit run --from-ref origin/integration/p800-core --to-ref HEAD
pytest -q test/test_kunlun_mixed_kv_dtype.py
pytest -q test
```

### Validation results · 验证结果

该分支在 P800 环境运行 `pytest -q test`，43 项通过。独立的 PyTorch 2.9.0 CPU 环境中，14 项通过，29 项因设备或可选依赖要求跳过。

- 新增真实设备测试覆盖 4 组精度组合和写入、直接预填充、分页预填充、解码 4 个阶段，原先 8 项失败、8 项通过。修复后 16 项均通过，另验证了不支持的类型报错和输入不被修改。
- Qwen3-0.6B TP2 双向混合精度、两组分块 256、同精度 FP16 和 BF16 各为 44/44，共 264 条。最后一次调整后复跑原始配置和反向分块配置，各 44/44。

### Compatibility and limits · 兼容性与验证边界

本分支基于 `integration/p800-core`，相对该基线仅包含混合精度变更。未验证量化模型、MLA 或完整推测解码，不据此声明支持新的 INT8/FP8 组合。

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
