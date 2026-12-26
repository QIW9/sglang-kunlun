<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# bug: A 128/96 KV write succeeds but returns corrupted values

## Bug Description

**Priority P0** · Baseline [`6b45561`](https://github.com/QIW9/sglang-kunlun/commit/6b45561853e4d140640b159d0393c95716668d1e) · [`sglang_kunlun/hooks/mem_cache/kunlun_pools.py`](https://github.com/QIW9/sglang-kunlun/blob/6b45561853e4d140640b159d0393c95716668d1e/sglang_kunlun/hooks/mem_cache/kunlun_pools.py)

Writing seven slots across pages of a four-head FP16 cache returns successfully. Keys read back exactly, while the live part of the values differs from the input. Startup and shape checks alone miss this silent error.

## Steps to Reproduce

Use this baseline to isolate the failure [`fix/kunlun-paged-kv-layout`](https://github.com/QIW9/sglang-kunlun/tree/48eea544d7a12d82e0cea78066994c4c489b9974).

On main with the plugin registered on P800, use distinct data for each token and head to expose a stride error.

```python
import torch
from sglang.srt.plugins import load_plugins

load_plugins()
from types import SimpleNamespace
from sglang_kunlun.hooks.mem_cache.kunlun_pools import KunlunMHATokenToKVPool

pool = KunlunMHATokenToKVPool(
    512, 128, torch.float16, 4, 128, 2, "cuda", False,
    v_head_dim=96, enable_alt_stream=False,
)
slots = torch.tensor([128, 255, 256, 398, 511, 607, 639], device="cuda")

def pattern(d):
    return torch.arange(7 * 4 * d).reshape(7, 4, d).remainder(997).half().cuda()

k, v = pattern(128), -pattern(96)
pool.set_kv_buffer(SimpleNamespace(layer_id=0), slots, k, v)
keys, values = pool.get_kv_buffer(0)
kr = keys[slots // 128, :, slots % 128]
vr = values[slots // 128, :, slots % 128]
print(torch.equal(kr, k), torch.equal(vr[..., :96], v))
assert torch.equal(vr[..., :96], v)
assert not vr[..., 96:].any()
```

The original code prints `True False` and fails the first assertion. Change the V width and slice bounds to 64 for a passing control. The same failure is reproducible on the B2 paged branch.

## Expected Behavior

All 96 live values per head and slot should match exactly, followed by 32 zeros. A value tensor already at the physical width should pass through. Reject shapes incompatible with the destination before dispatch.

## Additional Context

The physical width is 128. Different declared K/V widths previously triggered a fixed 64-element pad, producing 160 elements for a 96-wide value while the writer reads 128. Both 128/64 and 192/128 happen to differ by 64 and miss this failure.

Compare the contents of each head. Tensor shapes and a successful kernel return alone cannot detect this error.

TencentOS Server 3.2, two P800 OAM devices, driver 5.0.21.43. Python 3.10.22, SGLang 0.5.14, PyTorch 2.9.0+cu128 via torch_xmlir, kunlun_ops 0.1.204, xspeedgate_ops 1.4.0 and XCCL 3.1.8.1.

See the regression test in [`test/test_kunlun_value_padding.py`](https://github.com/QIW9/sglang-kunlun/blob/0f3b2a8656ab332355f7a6eb5281f44721a447cb/test/test_kunlun_value_padding.py).
