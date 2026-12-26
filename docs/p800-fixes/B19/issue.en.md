<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# bug: Kimi K2 expert selection reaches an unimplemented dedicated gate

## Bug Description

**Priority P1** · Baseline [`6b45561`](https://github.com/QIW9/sglang-kunlun/commit/6b45561853e4d140640b159d0393c95716668d1e) · [`sglang_kunlun/bootstrap/sgl_kernel_stub.py`](https://github.com/QIW9/sglang-kunlun/blob/6b45561853e4d140640b159d0393c95716668d1e/sglang_kunlun/bootstrap/sgl_kernel_stub.py)

With 384 experts and one group, SGLang calls `sgl_kernel.kimi_k2_moe_fused_gate`. The plugin stub raises `NotImplementedError` even though a matching operator is available locally.

## Steps to Reproduce

Use this baseline to isolate the failure [`fix/kunlun-moe-topk-stubs`](https://github.com/QIW9/sglang-kunlun/tree/762f7835dae2d895403915a7eeafd97235238c49).

Create 4×384 FP32 logits and a correction bias with seed 53. Use one group, top-k of eight and scale 1.5. Then try top-k of four with normalization disabled.

```python
import torch
from sglang.srt.plugins import load_plugins

load_plugins()
from sglang.srt.layers.moe.topk import TopKConfig, select_experts

g = torch.Generator().manual_seed(53)
x = torch.randn(4, 384, generator=g).cuda()
bias = (torch.randn(384, generator=g) * 0.25).cuda()
cfg = TopKConfig(
    top_k=8, use_grouped_topk=True, num_expert_group=1,
    topk_group=1, correction_bias=bias, renormalize=True,
    scoring_func="sigmoid", routed_scaling_factor=1.5,
    apply_routed_scaling_factor_on_output=True,
)
r = select_experts(x, x, cfg)
print(r.topk_ids.shape, r.topk_weights.sum(1).cpu())
```

## Expected Behavior

Select experts by sigmoid plus bias and read their unbiased sigmoid weights. This dedicated gate applies the scale only with normalization and output scaling enabled. Unnormalized results retain the raw weights. An omitted scale should behave as one.

## Additional Context

The dedicated gate and the general B15 grouped interface have different scaling contracts. Vary normalization, output scaling and the default factor independently in the reference.

One group of 384 experts selects a dedicated implementation. Multi-group routing tests do not cover this entry point.

TencentOS Server 3.2, two P800 OAM devices, driver 5.0.21.43. Python 3.10.22, SGLang 0.5.14, PyTorch 2.9.0+cu128 via torch_xmlir, kunlun_ops 0.1.204, xspeedgate_ops 1.4.0 and XCCL 3.1.8.1.

See the regression test in [`test/test_kunlun_kimi_gate.py`](https://github.com/QIW9/sglang-kunlun/blob/c9fde2227c5d804ba3394060e0421a637d3164a6/test/test_kunlun_kimi_gate.py).
