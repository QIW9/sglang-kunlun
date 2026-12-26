<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# bug: DeepSeek V4 reports half the actual token and page bytes for 16-bit KV

## Bug Description

**Priority P1** · Baseline [`6b45561`](https://github.com/QIW9/sglang-kunlun/commit/6b45561853e4d140640b159d0393c95716668d1e) · [`sglang_kunlun/hooks/mem_cache/deepseek_v4_memory_pool.py`](https://github.com/QIW9/sglang-kunlun/blob/6b45561853e4d140640b159d0393c95716668d1e/sglang_kunlun/hooks/mem_cache/deepseek_v4_memory_pool.py)

With FP16 or BF16 storage, `get_bytes_per_token()` returns 512 and `bytes_per_page_padded` returns 65,536. The device tensor measures 1,024 and 131,072 bytes respectively. Each row of a byte-addressed host mirror built from that metadata can hold only half a page.

## Steps to Reproduce

On main, load the plugin and create a two-layer pool with 128 tokens per page. Compare metadata against the actual page size. Temporarily omit the last assertion to print both dtypes on the affected code.

```python
import torch
from sglang.srt.plugins import load_plugins

load_plugins()
from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4SingleKVPool

for dtype in (torch.float16, torch.bfloat16):
    pool = DeepSeekV4SingleKVPool(256, 128, dtype, 448, 64, 2, "cuda", False)
    page = pool.kv_buffer[0][0]
    print(dtype, pool.get_bytes_per_token(), pool.bytes_per_page_padded,
          page.nbytes // 128, page.nbytes)
    assert pool.get_bytes_per_token() * 128 == pool.bytes_per_page_padded == page.nbytes
```

Then construct a `DeepSeekV4PagedHostPool` using `page_first_direct` and compare `item_bytes` with one device page per layer. The linked regression test includes the constructor and copy.

## Expected Behavior

Each token holds 448 NoPE and 64 RoPE elements. At two bytes per element the totals should be 1,024 bytes per token and 131,072 per page. Keep the device shape at `[3, 65536]` elements including the reserved page.

## Additional Context

Related to page accounting in upstream [#54](https://github.com/baidu-baige/sglang-kunlun/issues/54) and [#55](https://github.com/baidu-baige/sglang-kunlun/pull/55). This main-branch check also covers the token method. The reproduction measures capacity and makes no claim about a full-model crash.

The page contains 65,536 half-precision elements. A uint8 host mirror must reserve 131,072 bytes per row.

TencentOS Server 3.2, two P800 OAM devices, driver 5.0.21.43. Python 3.10.22, SGLang 0.5.14, PyTorch 2.9.0+cu128 via torch_xmlir, kunlun_ops 0.1.204, xspeedgate_ops 1.4.0 and XCCL 3.1.8.1.

See the regression test in [`test/test_kunlun_dsv4_page_bytes.py`](https://github.com/QIW9/sglang-kunlun/blob/56943bcb3e1d15ebf66b20dc7aa83e22979b700d/test/test_kunlun_dsv4_page_bytes.py).
