<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# feature: Avoid repeated Python signature inspection on kernel dispatch

## Feature Description

**Priority P2** · Baseline [`9649bfa`](https://github.com/QIW9/sglang-kunlun/commit/9649bfa73f7d7461b1a8e1d9c5f8c60c3f92eb63) · [`sglang_kunlun/kernels/kernel_ops.py`](https://github.com/QIW9/sglang-kunlun/blob/9f318acb21a3cdd7ca9dc496a1c6735593abde0d/sglang_kunlun/kernels/kernel_ops.py)

Record whether the implementation declares grid during launcher construction. Preserve per-launch grids, explicit overrides and direct-call semantics.

## Motivation / Use Case

Each `kernel[grid]` invocation uses inspect.signature to decide whether to forward grid. The signature is stable, so repeated reflection adds overhead to short calls.

Compare the optimization against [`fix/kunlun-moe-route-weights`](https://github.com/QIW9/sglang-kunlun/tree/9649bfa73f7d7461b1a8e1d9c5f8c60c3f92eb63).

Run the branch tests in a clean checkout with the plugin and runtime configured.

```bash
git fetch origin fix/kunlun-moe-route-weights perf/kunlun-kernel-launcher
git switch --detach origin/perf/kunlun-kernel-launcher
python -m pytest -q test/test_kunlun_kernel_launcher.py
```

Run the script below in the baseline and topic checkout roots. Warm each mock for 1,000 calls and report the median per-call time in microseconds across nine blocks of 25,000 calls.

```python
import importlib.util
import statistics
import sys
import timeit
from pathlib import Path
from unittest.mock import MagicMock, patch

name = "bench_ops"
path = Path("sglang_kunlun/kernels/kernel_ops.py")
spec = importlib.util.spec_from_file_location(name, path)
ops = importlib.util.module_from_spec(spec)
with patch.dict(sys.modules, {
    name: ops,
    "xspeedgate_ops": MagicMock(),
    "sglang_kunlun.kernels.dsv4_torch_shim": MagicMock(),
}):
    spec.loader.exec_module(ops)

def plain(a, b, c, d, n, *, BLOCK):
    return n

def indexed(a, b, c, d, n, *, BLOCK, grid=None):
    return n, grid

for impl in (plain, indexed):
    k = ops.KernelLauncher("sample", impl)
    def launch():
        return (k[(8,)])(None, None, None, None, 8, BLOCK=128)

    for _ in range(1000):
        launch()
    times = timeit.repeat(launch, number=25000, repeat=9)
    print(impl.__name__, round(statistics.median(times) * 1e6 / 25000, 3), launch(),flush=True)
```

## Additional Context

Check that two previously selected grids remain independent.

Check that two previously selected grids remain independent.

TencentOS Server 3.2, two P800 OAM devices, driver 5.0.21.43. Python 3.10.22, SGLang 0.5.14, PyTorch 2.9.0+cu128 via torch_xmlir, kunlun_ops 0.1.204, xspeedgate_ops 1.4.0 and XCCL 3.1.8.1.

See the regression test in [`test/test_kunlun_kernel_launcher.py`](https://github.com/QIW9/sglang-kunlun/blob/9f318acb21a3cdd7ca9dc496a1c6735593abde0d/test/test_kunlun_kernel_launcher.py).
