<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# feature: Remove redundant work and temporaries from sequence expansion

## Feature Description

**Priority P2** · Baseline [`9649bfa`](https://github.com/QIW9/sglang-kunlun/commit/9649bfa73f7d7461b1a8e1d9c5f8c60c3f92eb63) · [`sglang_kunlun/kernels/kernel_ops.py`](https://github.com/QIW9/sglang-kunlun/blob/f1bd816f790efcd914094c13f81e9224a0b59e64/sglang_kunlun/kernels/kernel_ops.py)

Subtract the cumulative offset from each start before a single expansion and add the flat token index. Extensions [2, 0, 4, 1] and lengths [10, 0, 128, 8096] should produce [9, 10, 125, 126, 127, 128, 8096].

## Motivation / Use Case

The existing implementation calls repeat_interleave separately for request starts and cumulative offsets, then performs arithmetic on both full vectors. The caller already knows the final output length.

Compare the optimization against [`fix/kunlun-moe-route-weights`](https://github.com/QIW9/sglang-kunlun/tree/9649bfa73f7d7461b1a8e1d9c5f8c60c3f92eb63).

Run the branch tests in a clean checkout with the plugin and runtime configured.

```bash
git fetch origin fix/kunlun-moe-route-weights perf/kunlun-sequence-expansion
git switch --detach origin/perf/kunlun-sequence-expansion
python -m pytest -q test/test_kunlun_sequence_expansion.py
```

Run the script below on the baseline and topic branch and compare the expand rows. Warm up 15 times and verify every value. Report the median per-call time across seven blocks of 80 calls.

```python
import statistics
import time
import torch
from sglang.srt.plugins import load_plugins

load_plugins()
from sglang_kunlun.kernels.kernel_ops import (
    create_chunked_prefix_cache_kv_indices,
    seqlens_expand_kernel,
)

torch.set_num_threads(1)
torch.cuda.set_device(0)


def block(call, k):
    torch.cuda.synchronize()
    tic = time.perf_counter()
    for _ in range(k):
        call()
    torch.cuda.synchronize()
    return (time.perf_counter() - tic) * 1e6 / k


def bench(n, width):
    table = torch.arange(n * 4096, dtype=torch.int32).view(n, -1)
    rows = torch.arange(n - 1, -1, -1, dtype=torch.int64)
    starts = torch.arange(n, dtype=torch.int32) % 32 + 128
    lengths = torch.tensor(
        [width if i % 5 != 2 else 0 for i in range(n)], dtype=torch.int32
    )
    seq = starts + lengths
    cu = torch.nn.functional.pad(lengths.cumsum(0, dtype=torch.int32), (1, 0))
    out = torch.empty(int(cu[-1]), dtype=torch.int32, device="cuda")
    expected = torch.cat(
        [table[r, a : a + b] for r, a, b in zip(rows, starts, lengths)]
    )
    positions = torch.cat(
        [
            torch.arange(a + 1, a + b + 1, dtype=torch.int32)
            for a, b in zip(starts, lengths)
        ]
    )
    table, rows, starts, lengths, seq, cu = [
        t.cuda() for t in (table, rows, starts, lengths, seq, cu)
    ]

    def prefix():
        create_chunked_prefix_cache_kv_indices(
            table, rows, starts, lengths, cu, out, table.shape[1]
        )

    def expand():
        seqlens_expand_kernel(lengths, seq, cu, out, n, BLOCK=width)

    for name, call, ref in [
        ("prefix", prefix, expected),
        ("expand", expand, positions),
    ]:
        k = max(6, 80 // n) if name == "prefix" else 80
        block(call, 15)
        torch.testing.assert_close(out.cpu(), ref)
        times = [block(call, k) for _ in range(7)]
        print(
            "TIME",
            name,
            n,
            width,
            out.numel(),
            round(statistics.median(times), 2),
            flush=True,
        )


for n in [1, 2, 4, 8, 32, 128]:
    for width in (8, 256):
        bench(n, width)
```

## Additional Context

The regression includes one extra padded metadata row and checks that the adjacent destination column stays untouched.

The regression includes one extra padded metadata row and checks that the adjacent destination column stays untouched.

TencentOS Server 3.2, two P800 OAM devices, driver 5.0.21.43. Python 3.10.22, SGLang 0.5.14, PyTorch 2.9.0+cu128 via torch_xmlir, kunlun_ops 0.1.204, xspeedgate_ops 1.4.0 and XCCL 3.1.8.1.

See the regression test in [`test/test_kunlun_sequence_expansion.py`](https://github.com/QIW9/sglang-kunlun/blob/f1bd816f790efcd914094c13f81e9224a0b59e64/test/test_kunlun_sequence_expansion.py).
