<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# bug: Decode exits with 15 free pages when the batch needs only six

## Bug Description

**Priority P0** · Baseline [`6b45561`](https://github.com/QIW9/sglang-kunlun/commit/6b45561853e4d140640b159d0393c95716668d1e) · [`sglang_kunlun/hooks/mem_cache/kunlun_allocator.py`](https://github.com/QIW9/sglang-kunlun/blob/6b45561853e4d140640b159d0393c95716668d1e/sglang_kunlun/hooks/mem_cache/kunlun_allocator.py)

Six of nine decode rows need a new page. The allocator treats the kernel’s padded read width of 16 as the minimum free capacity. Both ranks report `Decode out of memory` and the connection closes with 1,920 tokens, or 15 pages of 128 tokens, still available.

## Steps to Reproduce

Use this baseline to isolate the failure [`fix/kunlun-paged-kv-layout`](https://github.com/QIW9/sglang-kunlun/tree/48eea544d7a12d82e0cea78066994c4c489b9974).

Set `MODEL` to a local Qwen3-0.6B directory. Apply B2 to get past warm-up and omit the explicit backend to bypass B1. Start an isolated test server with 36 pages.

```bash
source setup_env.sh
export XPU_VISIBLE_DEVICES=0,1 CUDA_VISIBLE_DEVICES=0,1
unset SGLANG_PLATFORM SGLANG_USE_XPU
python -m sglang.launch_server \
  --model-path "$MODEL" --host 127.0.0.1 --port 31027 \
  --tp-size 2 --context-length 4096 --max-running-requests 16 \
  --mem-fraction-static 0.35 --random-seed 42 --dtype float16 \
  --max-total-tokens 4608 --page-size 128 --disable-overlap-schedule \
  --cuda-graph-max-bs-decode 16 --chunked-prefill-size 8192 --disable-radix-cache
```

Submit these lengths in one batch. This minimal request keeps the lengths and sampling settings of the measured workload and substitutes a repeated token for the prompt text.

```python
import requests

response = requests.post(
    "http://127.0.0.1:31027/generate",
    json={
        "input_ids": [[42] * n for n in [256, 255, 255] * 3],
        "sampling_params": {"temperature": 0, "max_new_tokens": 20, "ignore_eos": True},
    },
    timeout=60,
)
response.raise_for_status()
assert len(response.json()) == 9
```

Alternatively, call `alloc_decode` with `seq_lens_cpu = [258, 257, 257] * 3` and 6, 15 or 16 free pages.

## Expected Behavior

Allocate exactly six pages when available and advance the other three rows within their existing pages. Return no allocation without consuming pages if fewer than six remain.

## Additional Context

The allocator returned `None` with 6 and 15 pages, then succeeded with 16. The service comparison also included the B3 causality correction. The allocator test has no dependency on other fixes.

Capacity and kernel read width are separate quantities. Nine rows round up to 16, but only six rows cross a page boundary.

TencentOS Server 3.2, two P800 OAM devices, driver 5.0.21.43. Python 3.10.22, SGLang 0.5.14, PyTorch 2.9.0+cu128 via torch_xmlir, kunlun_ops 0.1.204, xspeedgate_ops 1.4.0 and XCCL 3.1.8.1.

See the regression test in [`test/test_kunlun_decode_allocator.py`](https://github.com/QIW9/sglang-kunlun/blob/363f42cb4ced26c360ee8abc10a733d0d71cfbd2/test/test_kunlun_decode_allocator.py).
