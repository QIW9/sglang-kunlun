<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# bug: Mixed scheduling loses cached context when KV offsets are missing

## Bug Description

**Priority P0** · Baseline [`6b45561`](https://github.com/QIW9/sglang-kunlun/commit/6b45561853e4d140640b159d0393c95716668d1e) · [`sglang_kunlun/hooks/layers/attention/kunlun_backend.py`](https://github.com/QIW9/sglang-kunlun/blob/6b45561853e4d140640b159d0393c95716668d1e/sglang_kunlun/hooks/layers/attention/kunlun_backend.py)

`MIXED` and `SPLIT_PREFILL` enter the prefill branch, but only `EXTEND` populated the cumulative lengths required by Kunlun. Missing KV offsets cause dispatch to use K/V from the current chunk. Cached requests can lose their history and diverge or repeat tokens while still returning HTTP 200.

## Steps to Reproduce

Use this baseline to isolate the failure [`fix/kunlun-shared-kv-prefill`](https://github.com/QIW9/sglang-kunlun/tree/c57860f8c269e0ac640787774ab8c2248682e5b4).

Start in a separate clean B13 checkout with the plugin reading the local tree and this fork as `origin`. Extract only the B20 regression file and run it.

```bash
git fetch origin fix/kunlun-mixed-batch-metadata
git show 9557b94446119a8316a4442588ca0852ca18a91a:test/test_kunlun_mixed_prefill.py > test/test_kunlun_mixed_prefill.py
python -m pytest -q test/test_kunlun_mixed_prefill.py
```

Row one prefills three tokens. Row two appends one token after a cached prefix of 128. Repeat with no prefix. For a serving check use Qwen3-0.6B, TP2, FP16 and 256-token chunks with overlap and Radix disabled. Toggle `--enable-mixed-chunk`. Start a 72-token continuation, then send six concurrent inputs of varying lengths. Repeat three times.

## Expected Behavior

With a prefix, Q offsets should be `[0, 3, 4]` and KV offsets `[0, 3, 132]`. Zero Q and K with only the last V set to 129 should average the final row over all 129 positions and yield 1. Without a prefix both sets of offsets should be `[0, 3, 4]`.

## Additional Context

The serving control was integrated commit `7f3aeb4` with B1–B19, isolating this failure from startup, paging and causal mask issues. Both ordinary EXTEND controls passed on the original branch. Four other cases lacked the required lengths.

Small timing changes affect batch membership. Use a fixed two-row operator test to isolate scheduling, then issue concurrent generation requests to check user-visible effects.

TencentOS Server 3.2, two P800 OAM devices, driver 5.0.21.43. Python 3.10.22, SGLang 0.5.14, PyTorch 2.9.0+cu128 via torch_xmlir, kunlun_ops 0.1.204, xspeedgate_ops 1.4.0 and XCCL 3.1.8.1.

See the regression test in [`test/test_kunlun_mixed_prefill.py`](https://github.com/QIW9/sglang-kunlun/blob/9557b94446119a8316a4442588ca0852ca18a91a/test/test_kunlun_mixed_prefill.py).
