<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# [Bugfix][Kernel][Attention] 修正 DeepSeek V4 半精度 KV 的 token 与页字节数

## PR Description · 变更说明

[对应的 Issue 描述与复现步骤](https://github.com/QIW9/sglang-kunlun/blob/docs/p800-bugfixes/docs/p800-fixes/B8/issue.zh-CN.md) · [`56943bc`](https://github.com/QIW9/sglang-kunlun/commit/56943bcb3e1d15ebf66b20dc7aa83e22979b700d) · [`main...fix/kunlun-dsv4-kv-byte-counts`](https://github.com/QIW9/sglang-kunlun/compare/main...fix/kunlun-dsv4-kv-byte-counts)

关联上游 [Issue #54](https://github.com/baidu-baige/sglang-kunlun/issues/54) 和 [PR #55](https://github.com/baidu-baige/sglang-kunlun/pull/55)。本次对 main 同时核对了每个 token 和每页的字节数。

<!-- FIX #xxxx -->
<!-- 提交到目标仓库时，请用已分配的正式 Issue 编号替换上方占位并移除注释。 -->

### Problem and impact · 问题与影响

使用 FP16 或 BF16 缓存时，`get_bytes_per_token()` 和 `bytes_per_page_padded` 分别给出 512 与 65536。直接测量设备张量得到 1024 与 131072 字节。按该值建立的字节型主机镜像每行只能容纳半页。

每页有 65536 个半精度元素，主机镜像使用 uint8。主机每行必须预留 131072 个字节。

### Implementation · 修复方案

把 448 + 64 作为每个 token 的元素数。按元素数创建对齐缓冲区，报告字节数时乘以存储类型的 `itemsize`。其他打包格式仍委托原始实现，避免改变其比例因子和页对齐规则。

- [`sglang_kunlun/hooks/mem_cache/deepseek_v4_memory_pool.py`](https://github.com/QIW9/sglang-kunlun/blob/56943bcb3e1d15ebf66b20dc7aa83e22979b700d/sglang_kunlun/hooks/mem_cache/deepseek_v4_memory_pool.py)
- [`test/test_kunlun_dsv4_page_bytes.py`](https://github.com/QIW9/sglang-kunlun/blob/56943bcb3e1d15ebf66b20dc7aa83e22979b700d/test/test_kunlun_dsv4_page_bytes.py)

### Test environment and commands · 测试环境与命令

TencentOS Server 3.2，双卡 P800 OAM，驱动 5.0.21.43。Python 3.10.22，SGLang 0.5.14，PyTorch 2.9.0+cu128 经 torch_xmlir 适配，kunlun_ops 0.1.204，xspeedgate_ops 1.4.0，XCCL 3.1.8.1。

以下命令假设 `origin` 指向该 fork，已配置昆仑运行时和插件，工作区干净。

```bash
git fetch origin main fix/kunlun-dsv4-kv-byte-counts
git switch --detach origin/fix/kunlun-dsv4-kv-byte-counts
pre-commit run --from-ref origin/main --to-ref HEAD
pytest -q test/test_kunlun_dsv4_page_bytes.py
pytest -q test
```

### Validation results · 验证结果

该分支在 P800 环境运行 `pytest -q test`，16 项通过。独立的 PyTorch 2.9.0 CPU 环境中，10 项通过，6 项因设备或可选依赖要求跳过。

- 11 个新增用例从 10 失败、1 通过变为全部通过。CPU 覆盖 FP16 和 BF16、页大小 1、64、128、256，以及打包格式委托。
- 在 P800 上分别构造两种半精度的两层设备池及真实主机镜像。每层基地址保持 2 MiB 对齐，按字节复制整页后转回原精度，逐元素完全一致。

### Compatibility and limits · 兼容性与验证边界

只调整半精度布局的计量单位，设备张量没有扩大。验证了主机镜像构造和整页复制，未启动完整 DeepSeek V4、TP8 或全链路 HiCache。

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
