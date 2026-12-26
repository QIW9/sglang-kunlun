<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# bug: 复用前层 KV 时预填充仍对空 K 调用 contiguous

## Bug Description · 问题描述

**优先级 P1** · 复测基线 [`6b45561`](https://github.com/QIW9/sglang-kunlun/commit/6b45561853e4d140640b159d0393c95716668d1e) · [`sglang_kunlun/hooks/layers/attention/kunlun_backend.py`](https://github.com/QIW9/sglang-kunlun/blob/6b45561853e4d140640b159d0393c95716668d1e/sglang_kunlun/hooks/layers/attention/kunlun_backend.py)

当另一层已写入 KV，本层只传 Q，`k=v=None` 且 `save_kv_cache=False`。`KunlunAttentionBackend.forward_extend` 在选择读取路径前对空 K 调用 `contiguous()`，触发 `AttributeError`。首块和已有 128 个前缀 token 两种情况都会失败。

## Steps to Reproduce · 复现步骤

用于隔离其他故障的复现基线为 [`fix/kunlun-prefill-causality`](https://github.com/QIW9/sglang-kunlun/tree/17781e120407bd6f169657652243475038477718)。

在独立干净工作区运行，`origin` 指向该 fork。用 B3 的实现配合 B13 的新增测试，隔离因果掩码差异。确保已配置插件，运行时从当前检出的目录加载代码。

```bash
git fetch origin fix/kunlun-prefill-causality fix/kunlun-shared-kv-prefill
git switch --detach origin/fix/kunlun-prefill-causality
case_dir="$(mktemp -d)"
git show origin/fix/kunlun-shared-kv-prefill:test/test_kunlun_prefill_causality.py \
  > "$case_dir/test_kunlun_prefill_causality.py"
PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" python -m pytest -q \
  "$case_dir/test_kunlun_prefill_causality.py" -k shared
```

测试构造 4 个查询、4 个头和 128 的头宽。Q 和缓存 K 全零，只有最后一个位置的 V 等于总 KV 长度。将检出版本换成 `origin/fix/kunlun-shared-kv-prefill` 重跑同一文件。

## Expected Behavior · 预期行为

缺少原始 K/V 时应通过页表读取前一层已写入的数据，包括第一个块。每个头前 3 个查询的输出应为零，最后 1 个为一。该共享层不应重新写入缓存。

## Additional Context · 补充信息

SGLang 0.5.14 的 `sglang/srt/models/gemma3n_causal.py` 在共享层将 K/V 都置为 `None`。首块中 Q 与 KV 的长度可以相同，仅凭长度差无法判断要读取缓存。

上游 RadixAttention 支持跨层复用 K/V。Gemma3n 的共享层把 K 和 V 都设为 None，前一层负责写入物理页。

TencentOS Server 3.2，双卡 P800 OAM，驱动 5.0.21.43。Python 3.10.22，SGLang 0.5.14，PyTorch 2.9.0+cu128 经 torch_xmlir 适配，kunlun_ops 0.1.204，xspeedgate_ops 1.4.0，XCCL 3.1.8.1。

对应的回归测试见 [`test/test_kunlun_prefill_causality.py`](https://github.com/QIW9/sglang-kunlun/blob/c57860f8c269e0ac640787774ab8c2248682e5b4/test/test_kunlun_prefill_causality.py)。
