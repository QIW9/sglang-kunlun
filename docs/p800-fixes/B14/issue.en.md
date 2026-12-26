<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# bug: Grouped sigmoid routing uses the wrong statistics-buffer argument

## Bug Description

**Priority P1** · Baseline [`6b45561`](https://github.com/QIW9/sglang-kunlun/commit/6b45561853e4d140640b159d0393c95716668d1e) · [`sglang_kunlun/kernels/sgl_kernel_kunlun/top_k.py`](https://github.com/QIW9/sglang-kunlun/blob/6b45561853e4d140640b159d0393c95716668d1e/sglang_kunlun/kernels/sgl_kernel_kunlun/top_k.py)

`sgl_kernel.moe_fused_gate` passes the statistics tensor as `block_static`. The installed operator expects `block_statistic` and raises `TypeError` before filling expert IDs and gate weights. A zero-row input also attempts a launch.

## Steps to Reproduce

Load the plugin in the Kunlun environment. Generate four tokens, 256 experts and a correction bias from a fixed seed. Keep four of eight groups and select eight experts.

```python
import torch
from sglang.srt.plugins import load_plugins

load_plugins()
from sgl_kernel import moe_fused_gate

g = torch.Generator().manual_seed(131)
x = torch.randn(4, 256, generator=g).cuda()
b = (torch.randn(256, generator=g) * 0.25).cuda()
w, ids = moe_fused_gate(x, b, 8, 4, 8, 0, 1.5, True)
print(w.sum(1).cpu(), ids.shape)
```

Repeat with the last argument set to False and with `x[:0]`.

## Expected Behavior

Return FP32 weights and INT32 IDs of shape `[4, 8]`. The weight sum per row should be 1.5 with output scaling and 1 without it. Empty inputs should return two `[0, 8]` buffers without launching an operator.

## Additional Context

Inspect `help(kunlun_ops.moe_sigmoid_group_topk_norm)` on a runtime exposing this API. Setting the number of fused shared experts to zero isolates the keyword error.

The correction bias affects ranking. Match weights by expert ID so a different order of the same expert set does not register as a numerical failure.

TencentOS Server 3.2, two P800 OAM devices, driver 5.0.21.43. Python 3.10.22, SGLang 0.5.14, PyTorch 2.9.0+cu128 via torch_xmlir, kunlun_ops 0.1.204, xspeedgate_ops 1.4.0 and XCCL 3.1.8.1.

See the regression test in [`test/test_kunlun_moe_gate.py`](https://github.com/QIW9/sglang-kunlun/blob/2f4322f8f22d2c36f44462f96db873085a6eb852/test/test_kunlun_moe_gate.py).
