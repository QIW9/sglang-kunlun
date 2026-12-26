<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# bug: Mixed model and KV dtypes fail decode graph capture and raw prefill

## Bug Description

**Priority P1** · Baseline [`6b45561`](https://github.com/QIW9/sglang-kunlun/commit/6b45561853e4d140640b159d0393c95716668d1e) · [`sglang_kunlun/hooks/layers/attention/kunlun_backend.py`](https://github.com/QIW9/sglang-kunlun/blob/6b45561853e4d140640b159d0393c95716668d1e/sglang_kunlun/hooks/layers/attention/kunlun_backend.py)

With an FP16 model and BF16 KV, both ranks allocate bfloat16 caches before the writer reads a missing `enable_int8_kv_cache` attribute. Bypassing only that lookup gets through graph capture, but warm-up then fails with `prefill_attention unimplemented`. Reversing the precision pair also fails in operator tests.

## Steps to Reproduce

Use this baseline to isolate the failure [`integration/p800-core`](https://github.com/QIW9/sglang-kunlun/tree/c63ca664e4bf7d3c26849a24874c94abe7724b86).

Use `integration/p800-core` to isolate this problem from launcher, layout and mask issues. Set `MODEL` to a local Qwen3-0.6B directory and leave decode graphs enabled.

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

Repeat with `--dtype bfloat16 --kv-cache-dtype float16`. Omit the KV option for a same-precision control. Use `--chunked-prefill-size 256` with a longer prompt to exercise paged prefill.

## Expected Behavior

Both directions should store KV in the requested dtype, present compatible Q/K/V inputs to the kernel and return attention outputs in the model input dtype. Unsupported conversions should produce a clear error before dispatch.

## Additional Context

Raw prefill takes original K/V while only Q is converted. Paged prefill and decode read the converted cache. Before the fix, the latter two paths returned the cache dtype instead of the input dtype in the mixed cases.

Check the KV write during graph capture and raw prefill during warm-up separately. The earlier failure can hide the second one.

TencentOS Server 3.2, two P800 OAM devices, driver 5.0.21.43. Python 3.10.22, SGLang 0.5.14, PyTorch 2.9.0+cu128 via torch_xmlir, kunlun_ops 0.1.204, xspeedgate_ops 1.4.0 and XCCL 3.1.8.1.

See the regression test in [`test/test_kunlun_mixed_kv_dtype.py`](https://github.com/QIW9/sglang-kunlun/blob/a82448c2ef1fecc5d753829a37ad5d54e91d7c96/test/test_kunlun_mixed_kv_dtype.py).
