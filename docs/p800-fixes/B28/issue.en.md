<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# bug: MLA cache writes target the wrong layer or raise IndexError when start_layer is nonzero

## Bug Description

**Priority P0** · Baseline [`0031e48`](https://github.com/QIW9/sglang-kunlun/commit/0031e48cc00f9e773b3c3bea2a4d89d976d4f434) · [`sglang_kunlun/hooks/mem_cache/kunlun_pools.py`](https://github.com/QIW9/sglang-kunlun/blob/0031e48cc00f9e773b3c3bea2a4d89d976d4f434/sglang_kunlun/hooks/mem_cache/kunlun_pools.py)

Each pipeline stage allocates an MLA cache for its local layers. SGLang subtracts start_layer on reads, but the Kunlun writer indexes the local list with a global layer ID. In a pool serving global layers 1 and 2, writing layer 1 silently sends the buffer for layer 2 to the kernel. Writing layer 2 raises `IndexError: list index out of range`.

## Steps to Reproduce

Use this baseline to isolate the failure [`fix/kunlun-mla-pool-init`](https://github.com/QIW9/sglang-kunlun/tree/0031e48cc00f9e773b3c3bea2a4d89d976d4f434).

Use a clean temporary checkout with the Kunlun runtime and load the plugin from that checkout. With origin pointing at this fork, check out the baseline and copy only the regression test.

```bash
git fetch origin fix/kunlun-mla-pool-init fix/kunlun-mla-local-layer
git switch --detach origin/fix/kunlun-mla-pool-init
git show origin/fix/kunlun-mla-local-layer:test/test_kunlun_mla_init.py > test/test_kunlun_mla_init.py
python -m pytest -q test/test_kunlun_mla_init.py
```

Use `-k "local_write_target or sharded_layer_writes"` to isolate the seven new cases. Set start_layer=1 and end_layer=3, write one layer at a time into a fresh two-layer pool, then inspect slots 255, 256 and 129 and all untouched positions. A pool starting at layer 0 provides the control.

## Expected Behavior

Writes to global layers 1 and 2 should select local buffers 0 and 1 respectively. Reading the target should return the exact concatenation of the 512 non-rotary and 64 rotary features. All other slots and the other layer should remain unchanged.

## Additional Context

A pool starting at zero masks the mismatch. Checking only for successful returns also misses an update to the adjacent layer. The kernel destination can be tested independently of model weights.

Slot indices refer to tokens. Valid token positions can still leave stale data for a later read if the write selects the wrong layer.

TencentOS Server 3.2, two P800 OAM devices, driver 5.0.21.43. Python 3.10.22, SGLang 0.5.14, PyTorch 2.9.0+cu128 via torch_xmlir, kunlun_ops 0.1.204, xspeedgate_ops 1.4.0 and XCCL 3.1.8.1.

See the regression test in [`test/test_kunlun_mla_init.py`](https://github.com/QIW9/sglang-kunlun/blob/d50d0753f9282c536436d4c6db15c8bbb29db1e0/test/test_kunlun_mla_init.py).
