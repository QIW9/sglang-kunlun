<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# [Bugfix][Kernel][Attention] 统一 Kunlun MHA 分页缓存布局并按槽位卸载

## PR Description · 变更说明

[对应的 Issue 描述与复现步骤](https://github.com/QIW9/sglang-kunlun/blob/docs/p800-bugfixes/docs/p800-fixes/B2/issue.zh-CN.md) · [`48eea54`](https://github.com/QIW9/sglang-kunlun/commit/48eea544d7a12d82e0cea78066994c4c489b9974) · [`main...fix/kunlun-paged-kv-layout`](https://github.com/QIW9/sglang-kunlun/compare/main...fix/kunlun-paged-kv-layout)

与上游 [Issue #36](https://github.com/baidu-baige/sglang-kunlun/issues/36) 中第二项相关。本次仅覆盖下述布局和卸载问题。

<!-- FIX #xxxx -->
<!-- 提交到目标仓库时，请用已分配的正式 Issue 编号替换上方占位并移除注释。 -->

### Problem and impact · 问题与影响

在修复前的 `main` 上，使用两张昆仑 P800，以 TP2、FP16 分别部署 Qwen3-0.6B 和 Qwen3-4B。两个模型都能加载权重，但在首次写入 KV 缓存时失败，服务无法就绪。Qwen3-4B 的报错发生在捕获解码图时，调用链为 `forward_decode` → `set_kv_buffer` → `reshape_and_cache`。

```text
RuntimeError: Tensor key_cache has wrong dim! Expected 4
```

当 K 和 V 的头维度相同时，缓存池分配三维缓冲区，而写入算子和分页读取都需要四维布局。头维度不同时，原有缓存已是四维，但直接展平成 token 行会混淆头和页内偏移，导致 CPU 卸载和回填访问错误槽位。分配器传入可选关键字 `mamba_indices` 时，原接口还会抛出 `TypeError`。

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
- Qwen3-0.6B 在 TP2 下验证了四组配置，分别为显式选择昆仑后端并关闭图执行、默认后端开启图执行、页大小 1 和页大小 256。四组均就绪，每组 44/44 条完整输出 token ID 序列与 CPU 参考一致，共 **176/176**。

**Qwen3-4B 双卡对照**

Qwen3-4B 有 36 层、32 个注意力头和 8 个 KV 头，每头维度为 128。TP2 下每卡有 4 个 KV 头。缓存容量为 32,768 个 token、每页 128 个 token 时，单层 K 或 V 缓冲区从 `[32896, 4, 128]` 改为 `[257, 4, 128, 128]`，包含预留的第 0 页，元素总数不变。

每组服务就绪后，对同一组 22 个输入分别执行串行和最多 8 路并发生成。输入长度为 4 至 1,536 个 token，`temperature=0`，`max_new_tokens=16`。下表按包含 EOS 的完整输出 token ID 序列与 CPU 参考逐条比对。

| 版本 | 预填充分块（token） | 服务状态 | 串行匹配 | 并发匹配 | 合计 |
| --- | ---: | --- | ---: | ---: | ---: |
| `main` [`6b45561`](https://github.com/QIW9/sglang-kunlun/commit/6b45561853e4d140640b159d0393c95716668d1e) | 8192 | 首次 KV 写入失败 | 未执行 | 未执行 | — |
| 仅 B2 [`48eea54`](https://github.com/QIW9/sglang-kunlun/commit/48eea544d7a12d82e0cea78066994c4c489b9974) | 8192 | 就绪 | 22/22 | 22/22 | **44/44** |
| 仅 B2 [`48eea54`](https://github.com/QIW9/sglang-kunlun/commit/48eea544d7a12d82e0cea78066994c4c489b9974) | 256 | 就绪 | 22/22 | 19/22 | **41/44** |
| B2 + B3 [`fa50a16`](https://github.com/QIW9/sglang-kunlun/commit/fa50a161c5669df74a1fef3103593e601cb6eec9) | 256 | 就绪 | 22/22 | 22/22 | **44/44** |

应用 B2 后，两种分块设置下均能完成预热。分块为 256 时，输入分别为 511、512、513 个 token 的三个并发请求均返回 HTTP 200，却只生成了 EOS（`[151645]`），预期为“Paris”和 EOS（`[59604, 151645]`）。最后一行是单独加入 [B3 预填充因果掩码修复](https://github.com/QIW9/sglang-kunlun/blob/docs/p800-bugfixes/docs/p800-fixes/B3/pr.zh-CN.md) 的对照，B3 不包含在本 PR 中。

**复测 Qwen3-4B**

将 `MODEL` 指向本地 Qwen3-4B 权重目录，在对应提交下使用插件入口启动服务。默认分块为 8192，设置 `CHUNK=256` 后重启可复测小分块。保留解码图，关闭 Radix 缓存和重叠调度。

```bash
source setup_env.sh
export XPU_VISIBLE_DEVICES=0,1 CUDA_VISIBLE_DEVICES=0,1
unset SGLANG_PLATFORM SGLANG_USE_XPU
python -m sglang_kunlun.launch \
  --model-path "$MODEL" --host 127.0.0.1 --port 31129 \
  --tp-size 2 --dtype float16 --attention-backend kunlun \
  --context-length 4096 --max-total-tokens 32768 --max-running-requests 16 \
  --mem-fraction-static 0.35 --random-seed 42 --cuda-graph-max-bs-decode 16 \
  --disable-overlap-schedule --disable-radix-cache \
  --chunked-prefill-size "${CHUNK:-8192}"
```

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
