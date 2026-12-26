<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# bug: Prefill calls contiguous on a missing key when reusing another layer’s KV

## Bug Description

**Priority P1** · Baseline [`6b45561`](https://github.com/QIW9/sglang-kunlun/commit/6b45561853e4d140640b159d0393c95716668d1e) · [`sglang_kunlun/hooks/layers/attention/kunlun_backend.py`](https://github.com/QIW9/sglang-kunlun/blob/6b45561853e4d140640b159d0393c95716668d1e/sglang_kunlun/hooks/layers/attention/kunlun_backend.py)

When a previous layer has populated KV, the current layer can pass only Q with `k=v=None` and `save_kv_cache=False`. `KunlunAttentionBackend.forward_extend` calls `contiguous()` on a missing key before choosing the read path. This raises `AttributeError` on both the first chunk and a chunk with a 128-token prefix.

## Steps to Reproduce

Use this baseline to isolate the failure [`fix/kunlun-prefill-causality`](https://github.com/QIW9/sglang-kunlun/tree/17781e120407bd6f169657652243475038477718).

Use a separate clean checkout with this fork as `origin`. Run the new B13 tests against B3 to isolate causality changes. Configure the plugin so the runtime loads the checked-out source.

```bash
git fetch origin fix/kunlun-prefill-causality fix/kunlun-shared-kv-prefill
git switch --detach origin/fix/kunlun-prefill-causality
case_dir="$(mktemp -d)"
git show origin/fix/kunlun-shared-kv-prefill:test/test_kunlun_prefill_causality.py \
  > "$case_dir/test_kunlun_prefill_causality.py"
PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" python -m pytest -q \
  "$case_dir/test_kunlun_prefill_causality.py" -k shared
```

The test uses four queries, four heads and a head width of 128. Q and cached K are zero. Only the last V is set to the total KV length. Switch to `origin/fix/kunlun-shared-kv-prefill` and run the same file again.

## Expected Behavior

When raw K/V are absent, read the pages already populated by the previous layer, even on the first chunk. In each head, the first three query outputs should be zero and the last one should be one. The sharing layer should not rewrite the cache.

## Additional Context

SGLang 0.5.14 sets K and V to `None` in shared layers in `sglang/srt/models/gemma3n_causal.py`. Query and KV lengths can be equal on the first chunk, so a length mismatch alone cannot identify all cached reads.

Upstream RadixAttention permits cross-layer KV sharing. Gemma3n shared layers pass None for both K and V after an earlier layer writes the pages.

TencentOS Server 3.2, two P800 OAM devices, driver 5.0.21.43. Python 3.10.22, SGLang 0.5.14, PyTorch 2.9.0+cu128 via torch_xmlir, kunlun_ops 0.1.204, xspeedgate_ops 1.4.0 and XCCL 3.1.8.1.

See the regression test in [`test/test_kunlun_prefill_causality.py`](https://github.com/QIW9/sglang-kunlun/blob/c57860f8c269e0ac640787774ab8c2248682e5b4/test/test_kunlun_prefill_causality.py).
