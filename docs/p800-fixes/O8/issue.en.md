<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# feature: Offer an opt-in fused operator for two-device FP16 Qwen3

## Feature Description

**Priority P2** · Baseline [`c63ca66`](https://github.com/QIW9/sglang-kunlun/commit/c63ca664e4bf7d3c26849a24874c94abe7724b86) · [`sglang_kunlun/hooks/models/qwen3.py`](https://github.com/QIW9/sglang-kunlun/blob/04d616ef6a40a75fc82925f6a5c2d742fb09954d/sglang_kunlun/hooks/models/qwen3.py)

Use split_norm_rope_neox2 only for supported unquantized models. The hook defaults to off. Keep native execution for incompatible layouts. Check Q/K values, unchanged V and generated sequences.

## Motivation / Use Case

QKV projection is followed by a split, two RMSNorm calls and rotary embedding. Dispatching these separately adds work on each small decode step. The 2D cache also differs from the layout expected by the fused Kunlun operator.

Compare the optimization against [`integration/p800-core`](https://github.com/QIW9/sglang-kunlun/tree/c63ca664e4bf7d3c26849a24874c94abe7724b86).

Run the branch tests in a clean checkout with the plugin and runtime configured.

```bash
git fetch origin integration/p800-core perf/kunlun-qwen3-fused-rope
git switch --detach origin/perf/kunlun-qwen3-fused-rope
python -m pytest -q test/test_kunlun_qwen3_fusion.py
```

On the optimization integration, launch Qwen3-0.6B twice with `SGLANG_KUNLUN_QWEN3_FUSED_ROPE=0` and `=1` before startup. Use TP2, FP16, page size 128, 8192-token chunks, capture limit 16, Radix off and overlap off. Check table preparation on both devices and send the same requests in order.

## Additional Context

The packed table adds 40 MiB at 40,960 positions. A single short comparison cannot predict gains at other loads or on other models.

The packed table adds 40 MiB at 40,960 positions. A single short comparison cannot predict gains at other loads or on other models.

TencentOS Server 3.2, two P800 OAM devices, driver 5.0.21.43. Python 3.10.22, SGLang 0.5.14, PyTorch 2.9.0+cu128 via torch_xmlir, kunlun_ops 0.1.204, xspeedgate_ops 1.4.0 and XCCL 3.1.8.1.

See the regression test in [`test/test_kunlun_qwen3_fusion.py`](https://github.com/QIW9/sglang-kunlun/blob/04d616ef6a40a75fc82925f6a5c2d742fb09954d/test/test_kunlun_qwen3_fusion.py).
