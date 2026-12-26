<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# bug: Grouped routing still normalizes expert weights when renormalize is false

## Bug Description

**Priority P0** · Baseline [`6b45561`](https://github.com/QIW9/sglang-kunlun/commit/6b45561853e4d140640b159d0393c95716668d1e) · [`sglang_kunlun/kernels/kernel_ops.py`](https://github.com/QIW9/sglang-kunlun/blob/6b45561853e4d140640b159d0393c95716668d1e/sglang_kunlun/kernels/kernel_ops.py)

`grouped_topk` ignores `renormalize=False`. The expert IDs are correct, but row normalization changes each expert’s contribution to the output. On a fixed example, every weight is 0.375 instead of 0.75. The call completes without an error.

## Steps to Reproduce

Use two rows of 128 zero logits with a bias that breaks some ties. Keep four experts and use a scale of 1.5.

```python
import torch
from sglang.srt.plugins import load_plugins

load_plugins()
from sglang.jit_kernel.grouped_topk import grouped_topk

x = torch.zeros(2, 128, device="cuda")
b = torch.full((128,), -2.0, device="cuda")
b[1] = -0.2
for normalize in (False, True):
    w, ids = grouped_topk(x, b, 1, 1, 4, normalize, 1.5)
    print(normalize, ids[0].tolist(), w[0].tolist())
```

## Expected Behavior

Both modes should return `[1, 0, 2, 3]`. The raw sigmoid probability is 0.5. Each weight should be `0.5 × 1.5 = 0.75` with normalization disabled and `0.5 / 2 × 1.5 = 0.375` when enabled.

## Additional Context

Check both the JIT compatibility entry point and SGLang’s `biased_grouped_topk_gpu`. Random cases with 64, 128 and 256 experts also showed weight differences.

Comparing expert IDs alone misses the failure. Compare weights at the same IDs and retain a normalized control on the same input.

TencentOS Server 3.2, two P800 OAM devices, driver 5.0.21.43. Python 3.10.22, SGLang 0.5.14, PyTorch 2.9.0+cu128 via torch_xmlir, kunlun_ops 0.1.204, xspeedgate_ops 1.4.0 and XCCL 3.1.8.1.

See the regression test in [`test/test_kunlun_grouped_weights.py`](https://github.com/QIW9/sglang-kunlun/blob/9649bfa73f7d7461b1a8e1d9c5f8c60c3f92eb63/test/test_kunlun_grouped_weights.py).
