<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# bug: 模型与缓存精度不同时，解码图捕获和首次预填充先后失败

## Bug Description · 问题描述

**优先级 P1** · 复测基线 [`6b45561`](https://github.com/QIW9/sglang-kunlun/commit/6b45561853e4d140640b159d0393c95716668d1e) · [`sglang_kunlun/hooks/layers/attention/kunlun_backend.py`](https://github.com/QIW9/sglang-kunlun/blob/6b45561853e4d140640b159d0393c95716668d1e/sglang_kunlun/hooks/layers/attention/kunlun_backend.py)

FP16 模型配 BF16 缓存时，两个 rank 都已分配 bfloat16 缓存，随后写入路径访问不存在的 `enable_int8_kv_cache`。单独绕过此属性后图捕获成功，预热又报 `prefill_attention unimplemented`。反向混合精度的算子测试也会失败。

## Steps to Reproduce · 复现步骤

用于隔离其他故障的复现基线为 [`integration/p800-core`](https://github.com/QIW9/sglang-kunlun/tree/c63ca664e4bf7d3c26849a24874c94abe7724b86)。

检出 `integration/p800-core` 以排除启动、布局及掩码问题。设置 `MODEL` 为本地 Qwen3-0.6B，保留解码图。

```bash
source setup_env.sh
export XPU_VISIBLE_DEVICES=0,1 CUDA_VISIBLE_DEVICES=0,1
unset SGLANG_PLATFORM SGLANG_USE_XPU
python -m sglang.launch_server \
  --model-path "$MODEL" --host 127.0.0.1 --port 31027 \
  --tp-size 2 --context-length 4096 --max-running-requests 16 \
  --mem-fraction-static 0.35 --random-seed 42 --dtype float16 \
  --max-total-tokens 32768 --page-size 128 --disable-overlap-schedule \
  --cuda-graph-max-bs-decode 16 --disable-radix-cache --kv-cache-dtype bf16
```

使用 `--dtype bfloat16 --kv-cache-dtype float16` 反向复测。省略 KV 精度选项作为同精度对照。用 `--chunked-prefill-size 256` 和超过 256 个 token 的输入覆盖分页分支。

## Expected Behavior · 预期行为

两种混合方向均应按指定类型存储 KV，算子应接收兼容的 Q/K/V，注意力输出应回到模型输入精度。未支持的缓存转换应在算子执行前给出明确错误。

## Additional Context · 补充信息

直接预填充使用原始 K/V，只有 Q 被转换。分页预填充和解码则读取已转换的缓存。实测未修复的两条路径会返回缓存精度，造成输出精度与输入不符。

需要分开检查图捕获时的 KV 写入和首次预热时的直接预填充。后者发生得更晚，可能被第一处异常遮蔽。

TencentOS Server 3.2，双卡 P800 OAM，驱动 5.0.21.43。Python 3.10.22，SGLang 0.5.14，PyTorch 2.9.0+cu128 经 torch_xmlir 适配，kunlun_ops 0.1.204，xspeedgate_ops 1.4.0，XCCL 3.1.8.1。

对应的回归测试见 [`test/test_kunlun_mixed_kv_dtype.py`](https://github.com/QIW9/sglang-kunlun/blob/a82448c2ef1fecc5d753829a37ad5d54e91d7c96/test/test_kunlun_mixed_kv_dtype.py)。
