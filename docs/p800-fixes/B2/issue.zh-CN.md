<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# bug: 等维 K/V 缓存在首次写入时被 reshape_and_cache 拒绝

## Bug Description · 问题描述

**优先级 P0** · 复测基线 [`6b45561`](https://github.com/QIW9/sglang-kunlun/commit/6b45561853e4d140640b159d0393c95716668d1e) · [`sglang_kunlun/hooks/mem_cache/kunlun_pools.py`](https://github.com/QIW9/sglang-kunlun/blob/6b45561853e4d140640b159d0393c95716668d1e/sglang_kunlun/hooks/mem_cache/kunlun_pools.py)

Qwen3-0.6B 双卡加载完成后，两端在第一次 forward 时报 `Tensor key_cache has wrong dim! Expected 4`。等维 K/V 被分配为三维，而写入和分页读取要求四维。现有异维缓存按 token 展平后还会混淆头和页内偏移，分配器传入 `mamba_indices` 时卸载直接抛出 TypeError。

## Steps to Reproduce · 复现步骤

将 `MODEL` 指向本地 Qwen3-0.6B。使用插件入口绕开标准启动器的参数解析问题。

```bash
source setup_env.sh
export XPU_VISIBLE_DEVICES=0,1 CUDA_VISIBLE_DEVICES=0,1
unset SGLANG_PLATFORM SGLANG_USE_XPU
python -m sglang_kunlun.launch \
  --model-path "$MODEL" --host 127.0.0.1 --port 31027 \
  --tp-size 2 --context-length 4096 --max-running-requests 16 \
  --mem-fraction-static 0.35 --random-seed 42 --dtype float16 \
  --max-total-tokens 32768 --attention-backend kunlun --disable-overlap-schedule \
  --disable-cuda-graph --disable-radix-cache
```

观察两端的首次写入。再构造两层、4 个头、K/V 维度 128/64 的池，将不同值写到槽位 128、255、256 后调用分配器的 `get_cpu_copy`，核对每个头的内容。

## Expected Behavior · 预期行为

等维和异维缓存都应按页提供四维张量，保留第 0 页。卸载和回填应逐层保留指定槽位的所有头，不改动其他槽位。

## Additional Context · 补充信息

每页 128 个 token 时，原等维缓存为 `[32896, 4, 128]`，期望为 `[257, 4, 128, 128]`，总元素数相同。与上游 [#36](https://github.com/baidu-baige/sglang-kunlun/issues/36) 中第二个问题相关。此处复测的是 main 和 P800。

同一进程的分配器通过关键字参数调用 MHA 的卸载接口。修正布局时必须同时核对该签名和非连续槽位的映射。

TencentOS Server 3.2，双卡 P800 OAM，驱动 5.0.21.43。Python 3.10.22，SGLang 0.5.14，PyTorch 2.9.0+cu128 经 torch_xmlir 适配，kunlun_ops 0.1.204，xspeedgate_ops 1.4.0，XCCL 3.1.8.1。

对应的回归测试见 [`test/test_kunlun_paged_kv.py`](https://github.com/QIW9/sglang-kunlun/blob/48eea544d7a12d82e0cea78066994c4c489b9974/test/test_kunlun_paged_kv.py)。
