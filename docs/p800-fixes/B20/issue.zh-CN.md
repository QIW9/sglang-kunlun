<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# bug: 混合调度缺少 KV 偏移导致解码行忽略历史上下文

## Bug Description · 问题描述

**优先级 P0** · 复测基线 [`6b45561`](https://github.com/QIW9/sglang-kunlun/commit/6b45561853e4d140640b159d0393c95716668d1e) · [`sglang_kunlun/hooks/layers/attention/kunlun_backend.py`](https://github.com/QIW9/sglang-kunlun/blob/6b45561853e4d140640b159d0393c95716668d1e/sglang_kunlun/hooks/layers/attention/kunlun_backend.py)

`MIXED` 和 `SPLIT_PREFILL` 进入预填充分支，但仅 `EXTEND` 填充昆仑所需的累计长度。内核选择逻辑遇到空的 KV 偏移后会使用当前块的 K/V，带前缀的请求可能丢失历史。双卡服务仍能返回 HTTP 200，输出却可能过早偏离或重复。

## Steps to Reproduce · 复现步骤

用于隔离其他故障的复现基线为 [`fix/kunlun-shared-kv-prefill`](https://github.com/QIW9/sglang-kunlun/tree/c57860f8c269e0ac640787774ab8c2248682e5b4)。

在独立干净工作区从 B13 开始，配置插件读取当前目录，`origin` 指向 fork。仅取出 B20 新增的测试文件运行。

```bash
git fetch origin fix/kunlun-mixed-batch-metadata
git show 9557b94446119a8316a4442588ca0852ca18a91a:test/test_kunlun_mixed_prefill.py > test/test_kunlun_mixed_prefill.py
python -m pytest -q test/test_kunlun_mixed_prefill.py
```

第一行预填充 3 个 token，第二行在 128 个缓存 token 后追加 1 个。测试还会去掉前缀作为对照。在服务端可使用 Qwen3-0.6B、TP2、FP16、256 分块，关闭 overlap 与 Radix，分别开关 `--enable-mixed-chunk`。先启动一个 72 token 续写，再并发提交 6 个长短不同的输入，重复 3 轮。

## Expected Behavior · 预期行为

有前缀时 Q 的累计长度为 `[0, 3, 4]`，KV 为 `[0, 3, 132]`。Q、K 全零且仅最后一个 V 为 129 时，最后一行应对 129 项取平均，得到 1。无前缀时 Q 与 KV 都应为 `[0, 3, 4]`。

## Additional Context · 补充信息

原服务对照为集成提交 `7f3aeb4`，已包含 B1 至 B19，避免其他启动、分页和因果掩码问题干扰。原始算子回归中，普通 EXTEND 两项通过，另外四项缺少所需的累计长度。

相同请求起始时间略有变化就会影响混合批次的组成。用固定两行的算子测试隔离调度差异，另用并发生成核实用户可见的影响。

TencentOS Server 3.2，双卡 P800 OAM，驱动 5.0.21.43。Python 3.10.22，SGLang 0.5.14，PyTorch 2.9.0+cu128 经 torch_xmlir 适配，kunlun_ops 0.1.204，xspeedgate_ops 1.4.0，XCCL 3.1.8.1。

对应的回归测试见 [`test/test_kunlun_mixed_prefill.py`](https://github.com/QIW9/sglang-kunlun/blob/9557b94446119a8316a4442588ca0852ca18a91a/test/test_kunlun_mixed_prefill.py)。
