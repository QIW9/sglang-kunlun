<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# [Bugfix][Kernel][Attention] 修复昆仑 MHA 分页 KV 缓存布局及 CPU 卸载与回填

## PR Description · 变更说明

[对应的 Issue 描述与复现步骤](https://github.com/QIW9/sglang-kunlun/blob/docs/p800-bugfixes/docs/p800-fixes/B2/issue.zh-CN.md) · [`48eea54`](https://github.com/QIW9/sglang-kunlun/commit/48eea544d7a12d82e0cea78066994c4c489b9974) · [`main...fix/kunlun-paged-kv-layout`](https://github.com/QIW9/sglang-kunlun/compare/main...fix/kunlun-paged-kv-layout)

本次修复对应 [#36](https://github.com/baidu-baige/sglang-kunlun/issues/36) 中的第 2 项缺陷。该 Issue 在 `v0.5.17-dev` 上报告，本次改动和验证基于 `main` 的 [`6b45561`](https://github.com/QIW9/sglang-kunlun/commit/6b45561853e4d140640b159d0393c95716668d1e)。

<!-- FIX #xxxx -->
<!-- 提交到目标仓库时，请用已分配的正式 Issue 编号替换上方占位并移除注释。 -->

### 1. 问题与影响

在修复前的 `main` 上，使用两张昆仑 P800 以 TP2、FP16 部署 **Qwen3-32B**。两张卡均加载完权重并分配了 KV 缓存，服务却在预热阶段首次写入 KV 时失败，无法就绪。本次关闭了解码图，报错调用链为 `forward_extend` → `set_kv_buffer` → `reshape_and_cache`。

```text
RuntimeError: Tensor key_cache has wrong dim! Expected 4
```

**缓存布局与内核要求不一致。** `KunlunMHATokenToKVPool._create_buffers()` 根据 K 和 V 的头维度是否相同选择不同的物理布局。写入算子 `reshape_and_cache` 要求四维分页缓存，等维分支却传入三维张量。

| 条件 | 修复前的缓冲区形状 | 维数 |
| --- | --- | --- |
| `head_dim == v_head_dim` | `[num_tokens, num_heads, head_dim]` | 3 |
| `head_dim != v_head_dim` | `[num_blocks, num_heads, page_size, head_dim]` | 4 |

**CPU 卸载和回填可能读写错误槽位。** 原版在 K/V 头维度不同时使用四维分页布局。在这一布局中，同一 token 的不同头由页内偏移维度隔开。直接将缓冲区展平成 token 行，会混淆头编号和页内偏移。跨页、非连续槽位的读写尤其需要保留这一映射关系。

**分配器与缓存池的接口不匹配。** 分页分配器会传入可选参数 `mamba_indices`。原有的卸载和回填方法不接受该关键字，调用会触发 `TypeError`。

### 2. 修复方案

统一按四维分页布局分配 K/V 缓冲区。保留第 0 页用于填充，末页不足一整页时向上取整。

```python
num_blocks = (self.size + self.page_size - 1) // self.page_size + 1
shape = (num_blocks, self.head_num, self.page_size, self.head_dim)
```

卸载和回填时，将逻辑槽位转换为物理页号和页内偏移，按调用方指定的顺序读取或写入每个 token 的所有头。

```python
block_idx = slots // self.page_size
block_offset = slots % self.page_size
indices = (block_idx, slice(None), block_offset)
```

- 更新 K/V 数据指针、字节步长和连续缓冲区元数据，按完整物理页报告单项字节数。
- 让 `get_cpu_copy` 和 `load_cpu_copy` 接受可选参数 `mamba_indices`，保留现有的分层、分块传输格式。

### 3. 修改文件

| 文件 | 修改内容 |
| --- | --- |
| [`sglang_kunlun/hooks/mem_cache/kunlun_pools.py`](https://github.com/QIW9/sglang-kunlun/blob/48eea544d7a12d82e0cea78066994c4c489b9974/sglang_kunlun/hooks/mem_cache/kunlun_pools.py) | 分页缓冲区分配、内存元数据、CPU 卸载与回填 |
| [`test/test_kunlun_paged_kv.py`](https://github.com/QIW9/sglang-kunlun/blob/48eea544d7a12d82e0cea78066994c4c489b9974/test/test_kunlun_paged_kv.py) | 布局、跨页访问和真实设备算子回归测试 |

### 4. 测试环境

| 组件 | 版本或配置 |
| --- | --- |
| OS | TencentOS Server 3.2 |
| Hardware | Kunlun P800 OAM × 2 |
| Driver | 5.0.21.43 |
| XCCL | 3.1.8.1 |
| Python | 3.10.22 |
| SGLang | 0.5.14 |
| PyTorch | 2.9.0+cu128 (torch_xmlir) |
| kunlun_ops | 0.1.204 |
| xspeedgate_ops | 1.4.0 |
| Model | [Qwen/Qwen3-32B](https://www.modelscope.cn/models/Qwen/Qwen3-32B) · `71e9ba7` |
| Tensor parallelism | TP2 |
| Dtype | FP16 |

### 5. Qwen3-32B 双卡验证

Qwen3-32B 使用 GQA，共 64 层、64 个查询头和 8 个 KV 头，K 和 V 的头维度均为 128。TP2 下每卡有 4 个 KV 头。两次启动均使用完整权重，KV 容量为 16,384 个 token，页长为 128，预填充分块和上下文长度均为 8,192。

| 版本 | 每卡每层 K 或 V 的形状 | 预热 | 生成结果 |
| --- | --- | --- | --- |
| `main` [`6b45561`](https://github.com/QIW9/sglang-kunlun/commit/6b45561853e4d140640b159d0393c95716668d1e) | `[16512, 4, 128]` | 写入时要求四维缓存，启动失败 | 未执行 |
| 仅本次修复 [`48eea54`](https://github.com/QIW9/sglang-kunlun/commit/48eea544d7a12d82e0cea78066994c4c489b9974) | `[129, 4, 128, 128]` | 成功，服务就绪 | **3/3**，每条生成 8 个 token |

修复后的 129 页包含 128 个可用页和预留的第 0 页。每层 K、V 缓冲区的元素总数保持不变。服务就绪后，向 `/generate` 一次提交 3 条输入，长度分别为 5、17 和 197 个 token，最长输入跨越两页。请求返回 HTTP 200，三条均以 `length` 结束。本次检查了生成长度，未与 CPU 参考逐 token 比对。

#### CPU 卸载与回填

原版服务在预热时退出，因此另起进程，按 Qwen3-32B 的单卡配置建立 64 层缓存池。在两张卡上分别写入可逐值核对的合成 K/V，调用昆仑写入算子和 SGLang 的 `Req.offload_kv_cache`、`Req.load_kv_cache`。

| 检查项 | 修复前（两张卡） | 修复后（两张卡） |
| --- | --- | --- |
| 跨页写入 | 均报缓存维度错误 | 均通过 |
| 卸载至 CPU | `get_cpu_copy` 拒绝 `mamba_indices` | 所选槽位的 K/V 逐值一致 |
| 逆序回填 | `load_cpu_copy` 拒绝 `mamba_indices` | 所选槽位的 K/V 逐值一致，第 0 页保持全零 |

原版卸载失败后，另行构造 CPU 副本以单独验证回填接口。修复后选取槽位 `128, 255, 256, 398, 511, 8301, 16511`，每次复制 2 行，核对 CPU 副本后清空设备缓存，按相反的槽位顺序回填。两张卡合计，卸载和回填各核对 **917,504 个 FP16 元素**。

#### 复现步骤

将 `MODEL` 设为本地 Qwen3-32B 权重目录，使用已配置昆仑运行时的 Python 环境。若解释器名称不是 `python`，可将 `PYTHON` 设为其路径。在 `6b45561` 和 `48eea54` 各自的仓库根目录运行同一命令，确保加载当前版本的插件。

```bash
source setup_env.sh
export XPU_VISIBLE_DEVICES=0,1 CUDA_VISIBLE_DEVICES=0,1
export XMLIR_ENABLE_FAST_FC=0 XMLIR_LINEAR_CACHE_PARAM=0
unset SGLANG_PLATFORM SGLANG_USE_XPU
"${PYTHON:-python}" -m sglang_kunlun.launch \
  --model-path "$MODEL" --served-model-name Qwen3-32B \
  --host 127.0.0.1 --port 31238 --tp-size 2 --dtype float16 \
  --attention-backend kunlun --reasoning-parser qwen3 \
  --context-length 8192 --max-total-tokens 16384 --page-size 128 \
  --chunked-prefill-size 8192 --max-running-requests 8 \
  --mem-fraction-static 0.88 --random-seed 42 \
  --disable-cuda-graph --cuda-graph-max-bs-decode 8 \
  --disable-radix-cache --disable-overlap-schedule \
  --model-loader-extra-config '{"num_threads":4}'
```

原版会在预热时报出上述维度错误。修复版就绪后，在另一个终端运行以下 Python 脚本验证生成结果。

```python
import requests

response = requests.post(
    "http://127.0.0.1:31238/generate",
    json={
        "text": [
            "The capital of France is",
            "1, 2, 3, 4, 5, 6,",
            "Hello! " * 95 + "What is 1+1?",
        ],
        "sampling_params": {"temperature": 0, "max_new_tokens": 8, "ignore_eos": True},
    },
    timeout=90,
)
response.raise_for_status()
meta = [item["meta_info"] for item in response.json()]
assert [item["prompt_tokens"] for item in meta] == [5, 17, 197]
assert all(item["completion_tokens"] == 8 for item in meta)
assert all(item["finish_reason"]["type"] == "length" for item in meta)
print("Qwen3-32B: 3/3")
```

#### 分支回归测试

以下命令假设工作区干净，`origin` 指向该 fork，已配置昆仑运行时，插件从当前工作区加载。

```bash
git fetch origin main fix/kunlun-paged-kv-layout
git switch --detach origin/fix/kunlun-paged-kv-layout
pre-commit run --from-ref origin/main --to-ref HEAD
"${PYTHON:-python}" -m pytest -q test/test_kunlun_paged_kv.py
"${PYTHON:-python}" -m pytest -q test
```

| 检查项 | 结果 |
| --- | --- |
| 新增 CPU 布局及往返测试 | 4/4 通过 |
| 新增 P800 真实算子测试 | 每张卡 2/2 通过 |
| P800 卡 0 分支全量测试 | **11/11 通过，0 失败，0 跳过** |
| P800 卡 1 分支全量测试 | **11/11 通过，0 失败，0 跳过** |
| 独立 CPU 环境（基础依赖） | 5 项通过，6 项跳过 |
| 独立 CPU 环境（补齐软件依赖） | 7 项通过，4 项跳过 |
| pre-commit | 通过 |

P800 卡 0 和卡 1 使用单卡可见设备分别运行完整测试。设备测试覆盖两层、四个 KV 头、七个跨页且不连续的槽位，以及 K/V 头维度 128/128 和 128/64。测试先卸载到 CPU，再清空设备缓冲区并按相反槽位顺序回填，逐头核对数据并确认第 0 页保持不变。CPU 环境无法替代需要 Kunlun 运行时和真实设备算子的测试。

### 6. 兼容性与验证边界

本次修改限于昆仑 MHA/GQA 缓存池及其 CPU 卸载接口。MLA 和 DeepSeek V4 专用缓存实现保持不变。#36 中的 `KVWriteLoc` 解包和图捕获问题需要单独处理。本次未验证完整 HiCache 流程或跨进程预填充与解码（PD）传输，也未修改其他 K/V 宽度差的填充逻辑。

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
