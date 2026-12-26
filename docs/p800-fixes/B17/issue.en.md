<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# bug: Non-grouped MoE warmup reaches unimplemented topk_softmax and topk_sigmoid

## Bug Description

**Priority P0** · Baseline [`6b45561`](https://github.com/QIW9/sglang-kunlun/commit/6b45561853e4d140640b159d0393c95716668d1e) · [`sglang_kunlun/bootstrap/sgl_kernel_stub.py`](https://github.com/QIW9/sglang-kunlun/blob/6b45561853e4d140640b159d0393c95716668d1e/sglang_kunlun/bootstrap/sgl_kernel_stub.py)

Through `select_experts` the plugin still exposes `sgl_kernel.topk_softmax` and `topk_sigmoid` as stubs that raise `NotImplementedError`. A two-device, randomly initialized tiny Qwen3MoE service exits during the softmax step of warmup.

## Steps to Reproduce

Use this baseline to isolate the failure [`fix/kunlun-moe-gate-dispatch`](https://github.com/QIW9/sglang-kunlun/tree/2f4322f8f22d2c36f44462f96db873085a6eb852).

Use four fixed FP32 rows, 128 experts and top-k of eight. Run softmax first, then limit the loop to sigmoid to reproduce the second entry point independently.

```python
import torch
from sglang.srt.plugins import load_plugins

load_plugins()
from sglang.srt.layers.moe.topk import TopKConfig, select_experts

g = torch.Generator().manual_seed(53)
x = torch.randn(4, 128, generator=g).cuda()
for scoring in ("softmax", "sigmoid"):
    cfg = TopKConfig(top_k=8, scoring_func=scoring, renormalize=True)
    r = select_experts(x, x, cfg)
    print(scoring, r.topk_ids.shape, r.topk_weights.sum(1).cpu())
```

The service check uses a randomly initialized FP16 Qwen3MoE with two layers, hidden size 512, eight experts and two active experts per token, seeded with 7801.

## Expected Behavior

Both scoring modes should fill 4×8 INT32 IDs and FP32 weights. Normalized rows should sum to approximately one. Correction bias changes ranking only. Weights should come from the original scores. Warmup should complete and the service should accept requests.

## Additional Context

This model exercises routing, tensor parallelism and decoding. Random text does not measure language quality. The serving control includes B1, B2, B3 and B6 for startup and ordinary attention.

Both entry points must fill caller-owned weight and index tensors in place. Returning new tensors alone would leave the caller reading uninitialized buffers.

TencentOS Server 3.2, two P800 OAM devices, driver 5.0.21.43. Python 3.10.22, SGLang 0.5.14, PyTorch 2.9.0+cu128 via torch_xmlir, kunlun_ops 0.1.204, xspeedgate_ops 1.4.0 and XCCL 3.1.8.1.

See the regression test in [`test/test_kunlun_moe_topk.py`](https://github.com/QIW9/sglang-kunlun/blob/762f7835dae2d895403915a7eeafd97235238c49/test/test_kunlun_moe_topk.py).
