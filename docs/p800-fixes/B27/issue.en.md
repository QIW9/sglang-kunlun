<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# bug: SGLang 0.5.14 fails to construct a plain MLA pool with index_head_dim=None

## Bug Description

**Priority P1** · Baseline [`48eea54`](https://github.com/QIW9/sglang-kunlun/commit/48eea544d7a12d82e0cea78066994c4c489b9974) · [`sglang_kunlun/hooks/mem_cache/kunlun_pools.py`](https://github.com/QIW9/sglang-kunlun/blob/48eea544d7a12d82e0cea78066994c4c489b9974/sglang_kunlun/hooks/mem_cache/kunlun_pools.py)

The out-of-tree pool factory passes `index_head_dim=None` even when DSA indexing is disabled. The inherited constructor of the Kunlun MLA pool has no such keyword. A reduced DeepSeek-V2-Lite-Chat configuration fails before warm-up with `TypeError: MLATokenToKVPool.__init__() got an unexpected keyword argument 'index_head_dim'`.

## Steps to Reproduce

Use this baseline to isolate the failure [`fix/kunlun-paged-kv-layout`](https://github.com/QIW9/sglang-kunlun/tree/48eea544d7a12d82e0cea78066994c4c489b9974).

Use a clean temporary checkout with the Kunlun runtime and load the plugin from that checkout. With origin pointing at this fork, check out the baseline and copy only the regression test.

```bash
git fetch origin fix/kunlun-paged-kv-layout fix/kunlun-mla-pool-init
git switch --detach origin/fix/kunlun-paged-kv-layout
git show origin/fix/kunlun-mla-pool-init:test/test_kunlun_mla_init.py > test/test_kunlun_mla_init.py
python -m pytest -q test/test_kunlun_mla_init.py
```

Compare omission and explicit None with a minimal base class. Then use the platform entry point to build a two-layer BF16 pool with capacity 256, page size 128, KV rank 512 and RoPE dimension 64. Explicit None and device construction fail on the baseline. Two controls pass.

## Expected Behavior

Omitting the keyword and passing None should construct equivalent plain MLA pools. A nonempty dimension should explicitly require the DSA pool. Other invalid keywords should still fail in the base constructor.

## Additional Context

The platform selects the class through `get_mla_kv_pool_cls()`. The CPU tests isolate argument forwarding. The device test checks the registered class and its actual buffers.

Constructing the base class with the keyword omitted misses the failure. Passing None explicitly matches the platform factory.

TencentOS Server 3.2, two P800 OAM devices, driver 5.0.21.43. Python 3.10.22, SGLang 0.5.14, PyTorch 2.9.0+cu128 via torch_xmlir, kunlun_ops 0.1.204, xspeedgate_ops 1.4.0 and XCCL 3.1.8.1.

See the regression test in [`test/test_kunlun_mla_init.py`](https://github.com/QIW9/sglang-kunlun/blob/0031e48cc00f9e773b3c3bea2a4d89d976d4f434/test/test_kunlun_mla_init.py).
