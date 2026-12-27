<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# feature: 按批次大小选择分块前缀索引生成方式

## Feature Description · 功能描述

**优先级 P2** · 对照基线 [`9649bfa`](https://github.com/QIW9/sglang-kunlun/commit/9649bfa73f7d7461b1a8e1d9c5f8c60c3f92eb63) · [`sglang_kunlun/kernels/kernel_ops.py`](https://github.com/QIW9/sglang-kunlun/blob/9f6db6c15e10c763665fd75d395f9792aa650079/sglang_kunlun/kernels/kernel_ops.py)

按请求顺序展平 token 槽位，保留零长度请求、INT32 和 INT64 输出以及跨步目标。避免在循环内逐项调用 Tensor.item。

## Motivation / Use Case · 使用场景与动机

每行在 Python 循环内读取请求编号、起点、长度和输出偏移。短前缀也会引入多次设备标量同步，批次越大开销越高。

优化分支的对照基线为 [`fix/kunlun-moe-route-weights`](https://github.com/QIW9/sglang-kunlun/tree/9649bfa73f7d7461b1a8e1d9c5f8c60c3f92eb63)。

在已配置插件和运行时的干净工作区运行分支回归。

```bash
git fetch origin fix/kunlun-moe-route-weights perf/kunlun-prefix-indices
git switch --detach origin/perf/kunlun-prefix-indices
python -m pytest -q test/test_kunlun_prefix_indices.py
```

在基线与本分支分别运行下方脚本，对比 prefix 行。倒序选取请求，每五行中有一行为空。每种形状预热 15 次，对七个同步计时块的每次调用开销取中位数。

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

单行两种长度都略有变慢，收益集中在多行批次。

单行两种长度都略有变慢，收益集中在多行批次。

TencentOS Server 3.2，双卡 P800 OAM，驱动 5.0.21.43。Python 3.10.22，SGLang 0.5.14，PyTorch 2.9.0+cu128 经 torch_xmlir 适配，kunlun_ops 0.1.204，xspeedgate_ops 1.4.0，XCCL 3.1.8.1。

对应的回归测试见 [`test/test_kunlun_prefix_indices.py`](https://github.com/QIW9/sglang-kunlun/blob/9f6db6c15e10c763665fd75d395f9792aa650079/test/test_kunlun_prefix_indices.py)。
