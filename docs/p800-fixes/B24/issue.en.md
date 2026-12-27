<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# bug: Kunlun MHA ignores a non-default per-layer score scale

## Bug Description

**Priority P1** · Baseline [`9557b94`](https://github.com/QIW9/sglang-kunlun/commit/9557b94446119a8316a4442588ca0852ca18a91a) · [`sglang_kunlun/hooks/layers/attention/kunlun_backend.py`](https://github.com/QIW9/sglang-kunlun/blob/912926057334968e457f52c61aad50a130ed62af/sglang_kunlun/hooks/layers/attention/kunlun_backend.py)

When layer.scaling differs from the inverse square root of the head width, Kunlun MHA still uses the default coefficient. Output shapes and types look normal while attention probabilities change.

## Steps to Reproduce

Use this baseline to isolate the failure [`fix/kunlun-mixed-batch-metadata`](https://github.com/QIW9/sglang-kunlun/tree/9557b94446119a8316a4442588ca0852ca18a91a).

In a separate clean checkout, extract only the new test into the baseline. Use the Kunlun runtime and load the plugin from that checkout.

```bash
git fetch origin fix/kunlun-mixed-batch-metadata fix/kunlun-attention-scale
git switch --detach origin/fix/kunlun-mixed-batch-metadata
git show origin/fix/kunlun-attention-scale:test/test_kunlun_attention_scale.py > test/test_kunlun_attention_scale.py
python -m pytest -q test/test_kunlun_attention_scale.py
```

Use four heads, width 128 and page size 128. The final query has dot products [0, 8] and values 0 and 1. Compare the default with 0.25 across raw prefill, paged prefill, decode, target verification and draft extension.

## Expected Behavior

Each component of the final query should equal sigmoid(8 × scale), approximately 0.8808 at 0.25 and 0.6698 at the default. Preserve Q.

## Additional Context

The prefill operator multiplies its built-in coefficient by alpha. Passing the absolute coefficient there would apply scaling twice.

The prefill operator multiplies its built-in coefficient by alpha. Passing the absolute coefficient there would apply scaling twice.

TencentOS Server 3.2, two P800 OAM devices, driver 5.0.21.43. Python 3.10.22, SGLang 0.5.14, PyTorch 2.9.0+cu128 via torch_xmlir, kunlun_ops 0.1.204, xspeedgate_ops 1.4.0 and XCCL 3.1.8.1.

See the regression test in [`test/test_kunlun_attention_scale.py`](https://github.com/QIW9/sglang-kunlun/blob/912926057334968e457f52c61aad50a130ed62af/test/test_kunlun_attention_scale.py).
