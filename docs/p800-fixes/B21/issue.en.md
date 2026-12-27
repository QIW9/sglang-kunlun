<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# bug: Speculative draft allocation leaves the INT64 destination unchanged

## Bug Description

**Priority P1** · Baseline [`9649bfa`](https://github.com/QIW9/sglang-kunlun/commit/9649bfa73f7d7461b1a8e1d9c5f8c60c3f92eb63) · [`sglang_kunlun/kernels/kernel_ops.py`](https://github.com/QIW9/sglang-kunlun/blob/681d4cebe70db7bae2e98a7d9d77b40e62c65e47/sglang_kunlun/kernels/kernel_ops.py)

EAGLE supplies an INT64 `out_cache_loc`. The Kunlun operator writes in place to INT32. The wrapper discarded the converted temporary and returned normally, leaving stale slot IDs in the caller’s tensor.

## Steps to Reproduce

Use this baseline to isolate the failure [`fix/kunlun-moe-route-weights`](https://github.com/QIW9/sglang-kunlun/tree/9649bfa73f7d7461b1a8e1d9c5f8c60c3f92eb63).

In a separate clean checkout, extract only the new test into the baseline. Use the Kunlun runtime and load the plugin from that checkout.

```bash
git fetch origin fix/kunlun-moe-route-weights fix/kunlun-draft-cache-locations
git switch --detach origin/fix/kunlun-moe-route-weights
git show origin/fix/kunlun-draft-cache-locations:test/test_kunlun_draft_cache_locs.py > test/test_kunlun_draft_cache_locs.py
python -m pytest -q test/test_kunlun_draft_cache_locs.py
```

Use an eight-column table, request order [1, 0] and two draft steps. Initialize the output to -1 and compare INT32 with INT64. The device tests also permute three requests and vary top-k and draft steps.

## Expected Behavior

When the mock writes [9, 10, 3, 4], the caller should observe all four locations. Both output types should return the same slots in request order.

## Additional Context

The CPU mock isolates writeback. The device tests enter through SGLang’s `assign_draft_cache_locs_contiguous`.

The CPU mock isolates writeback. The device tests enter through SGLang’s `assign_draft_cache_locs_contiguous`.

TencentOS Server 3.2, two P800 OAM devices, driver 5.0.21.43. Python 3.10.22, SGLang 0.5.14, PyTorch 2.9.0+cu128 via torch_xmlir, kunlun_ops 0.1.204, xspeedgate_ops 1.4.0 and XCCL 3.1.8.1.

See the regression test in [`test/test_kunlun_draft_cache_locs.py`](https://github.com/QIW9/sglang-kunlun/blob/681d4cebe70db7bae2e98a7d9d77b40e62c65e47/test/test_kunlun_draft_cache_locs.py).
