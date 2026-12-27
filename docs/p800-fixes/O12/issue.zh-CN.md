<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# feature: 减少序列位置展开中的重复计算和临时张量

## Feature Description · 功能描述

**优先级 P2** · 对照基线 [`9649bfa`](https://github.com/QIW9/sglang-kunlun/commit/9649bfa73f7d7461b1a8e1d9c5f8c60c3f92eb63) · [`sglang_kunlun/kernels/kernel_ops.py`](https://github.com/QIW9/sglang-kunlun/blob/f1bd816f790efcd914094c13f81e9224a0b59e64/sglang_kunlun/kernels/kernel_ops.py)

先计算每个请求的起点减累计偏移，再按请求长度展开一次并加上扁平位置。输入 [2, 0, 4, 1]、总长度 [10, 0, 128, 8096] 应得到 [9, 10, 125, 126, 127, 128, 8096]。

## Motivation / Use Case · 使用场景与动机

原实现对请求起点和累计偏移各调用一次 repeat_interleave，再对两组完整向量做加减。两次展开都能利用调用方已知的输出长度。

优化分支的对照基线为 [`fix/kunlun-moe-route-weights`](https://github.com/QIW9/sglang-kunlun/tree/9649bfa73f7d7461b1a8e1d9c5f8c60c3f92eb63)。

在已配置插件和运行时的干净工作区运行分支回归。

```bash
git fetch origin fix/kunlun-moe-route-weights perf/kunlun-sequence-expansion
git switch --detach origin/perf/kunlun-sequence-expansion
python -m pytest -q test/test_kunlun_sequence_expansion.py
```

分别在基线和本分支运行下方脚本，对比 expand 行。先预热 15 次并逐项校验，再计时 7 组，每组 80 次，取每次调用耗时的中位数。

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

## Additional Context · 补充信息

测试额外传入一行无效的填充元数据，并核对输出相邻列未被覆盖。

测试额外传入一行无效的填充元数据，并核对输出相邻列未被覆盖。

TencentOS Server 3.2，双卡 P800 OAM，驱动 5.0.21.43。Python 3.10.22，SGLang 0.5.14，PyTorch 2.9.0+cu128 经 torch_xmlir 适配，kunlun_ops 0.1.204，xspeedgate_ops 1.4.0，XCCL 3.1.8.1。

对应的回归测试见 [`test/test_kunlun_sequence_expansion.py`](https://github.com/QIW9/sglang-kunlun/blob/f1bd816f790efcd914094c13f81e9224a0b59e64/test/test_kunlun_sequence_expansion.py)。
