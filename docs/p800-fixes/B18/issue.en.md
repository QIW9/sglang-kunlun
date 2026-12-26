<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# bug: Grouped routing selects an incompatible FlashInfer backend on Kunlun

## Bug Description

**Priority P1** · Baseline [`6b45561`](https://github.com/QIW9/sglang-kunlun/commit/6b45561853e4d140640b159d0393c95716668d1e) · [`sglang_kunlun/hooks/layers/moe/topk.py`](https://github.com/QIW9/sglang-kunlun/blob/6b45561853e4d140640b159d0393c95716668d1e/sglang_kunlun/hooks/layers/moe/topk.py)

For a correction bias with multiple groups, a single routed slot or fused shared experts, `select_experts` can still enter FlashInfer. The observed `BackendSupportedError` reports `fused_topk_deepseek does not support compute capability 80`. Disabling the FlashInfer environment flag alone did not prevent this dispatch.

## Steps to Reproduce

Use this baseline to isolate the failure [`fix/kunlun-moe-route-weights`](https://github.com/QIW9/sglang-kunlun/tree/9649bfa73f7d7461b1a8e1d9c5f8c60c3f92eb63).

Use 256 experts in eight groups of 32 and retain the four best groups. Enable bias, normalization and output scaling through the model-facing API.

```python
import torch
from sglang.srt.plugins import load_plugins

load_plugins()
from sglang.srt.layers.moe.topk import TopKConfig, select_experts

g = torch.Generator().manual_seed(53)
x = torch.randn(4, 256, generator=g).cuda()
bias = (torch.randn(256, generator=g) * 0.25).cuda()
cfg = TopKConfig(
    top_k=8, use_grouped_topk=True, num_expert_group=8,
    topk_group=4, correction_bias=bias, renormalize=True,
    scoring_func="sigmoid", routed_scaling_factor=1.5,
    apply_routed_scaling_factor_on_output=True,
)
r = select_experts(x, x, cfg)
print(r.topk_ids.shape, r.topk_weights.sum(1).cpu())
```

Repeat with `num_fused_shared_experts` set to one or two. Raise total top-k to nine or ten to keep eight routed experts.

## Expected Behavior

Routed experts should come from the highest-scoring groups. With normalization and output scaling, routed weights should sum to 1.5 per row. Shared experts should occupy additional columns with consecutive logical IDs starting at 256.

## Additional Context

The B15 baseline already corrects unnormalized weights. This reproduction verifies dispatch through the upper layer, group ranking, output scaling and placement of shared slots.

Use select_experts to reach the upstream dispatcher. Calling the underlying operator directly bypasses the failing backend choice.

TencentOS Server 3.2, two P800 OAM devices, driver 5.0.21.43. Python 3.10.22, SGLang 0.5.14, PyTorch 2.9.0+cu128 via torch_xmlir, kunlun_ops 0.1.204, xspeedgate_ops 1.4.0 and XCCL 3.1.8.1.

See the regression test in [`test/test_kunlun_grouped_backend.py`](https://github.com/QIW9/sglang-kunlun/blob/0bdfbd696cd0c7671103ba1b084348ee5d142809/test/test_kunlun_grouped_backend.py).
