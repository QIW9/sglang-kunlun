<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# feature: 消除预填充元数据构建时重复的长度计算和设备同步

## Feature Description · 功能描述

**优先级 P2** · 复测基线 [`6b45561`](https://github.com/QIW9/sglang-kunlun/commit/6b45561853e4d140640b159d0393c95716668d1e) · [`sglang_kunlun/hooks/layers/attention/kunlun_backend.py`](https://github.com/QIW9/sglang-kunlun/blob/6b45561853e4d140640b159d0393c95716668d1e/sglang_kunlun/hooks/layers/attention/kunlun_backend.py)

从调度器的主机张量直接生成 INT32 累计偏移，避免等候设备回读。没有前缀时共用只读 Q/KV 偏移，有前缀时分别生成。各批次的张量应彼此独立。

## Motivation / Use Case · 使用场景与动机

调度器已经提供 CPU 侧长度。通用注意力后端仍把长度张量重新包装成张量，重复计算查询偏移，再从设备同步取回已在主机算过的 KV 偏移。每次分块预填充都会支付这部分开销。

优化分支的对照基线为 [`fix/kunlun-mixed-batch-metadata`](https://github.com/QIW9/sglang-kunlun/tree/9557b94446119a8316a4442588ca0852ca18a91a)。

在同一张空闲 P800 上分别检出基线和优化分支，确保插件读取当前目录。每种输入预热 45 次，计时 9 组，每组 150 次，按原版、优化版、优化版、原版的顺序各启动独立进程。每个版本取 18 组每次调用时间的中位数。前缀列为 1024 时，行号除以 3 余 1 的行仍使用零前缀。

```python
from types import SimpleNamespace as NS
import json
import statistics
import time
import warnings

import torch
from sglang.srt.plugins import load_plugins

load_plugins()
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang_kunlun.hooks.layers.attention.kunlun_backend import KunlunAttentionBackend

warnings.filterwarnings("ignore", message="To copy construct from a tensor.*")
torch.set_num_threads(1)
torch.cuda.set_device(0)


def run(n, prefix):
    inp = torch.arange(n * 2048, device="cuda", dtype=torch.int32).view(n, 2048)
    model = NS(
        use_sliding_window_kv_pool=False,
        req_to_token_pool=NS(req_to_token=inp),
        page_size=128,
        topk=1,
        device="cuda",
        _maybe_init_local_attn_metadata=lambda *a: None,
    )
    q = [128 - i % 17 for i in range(n)]
    p = [prefix if i % 3 != 1 else 0 for i in range(n)]
    seq = torch.tensor([u + v for u, v in zip(q, p)], dtype=torch.int64)
    batch = NS(
        batch_size=n,
        forward_mode=ForwardMode.EXTEND,
        req_pool_indices=torch.arange(n, device="cuda"),
        seq_lens_cpu=seq,
        seq_lens=seq.cuda(),
        extend_seq_lens=torch.tensor(q, dtype=torch.int32, device="cuda"),
        extend_seq_lens_cpu=q,
        extend_prefix_lens_cpu=p,
        encoder_lens=None,
    )

    def take(k):
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(k):
            KunlunAttentionBackend.init_forward_metadata(model, batch)
        torch.cuda.synchronize()
        return (time.perf_counter() - t) * 1e6 / k

    take(45)
    xs = [take(150) for _ in range(9)]
    meta = model.forward_metadata
    extra = meta.extra_attn_metadata
    assert (
        extra.cu_seqlens_q_cpu.tolist()
        == meta.cu_seqlens_q.tolist()
        == [0] + torch.tensor(q).cumsum(0).tolist()
    )
    assert (
        extra.kv_lod_cpu.tolist()
        == meta.cu_seqlens_k.tolist()
        == [0] + seq.cumsum(0).tolist()
    )
    print(
        "DATA",
        json.dumps(
            [n, prefix, round(statistics.median(xs), 2), [round(x, 2) for x in xs]]
        ),
        flush=True,
    )


for n in [1, 8, 32, 128]:
    for prefix in (0, 1024):
        run(n, prefix)
```

## Additional Context · 补充信息

基线包含 B20 的混合与分段预填充修复。下表为每次准备元数据的微秒数，期间核对了 CPU 与设备上的完整累计向量。

| Batch | Prefix | Before (µs) | After (µs) | Reduction |
| --- | --- | --- | --- | --- |
| 1 | 0 | 223.51 | 153.94 | 31.1% |
| 1 | 1024 | 261.74 | 189.57 | 27.6% |
| 8 | 0 | 238.79 | 167.38 | 29.9% |
| 8 | 1024 | 278.70 | 205.02 | 26.4% |
| 32 | 0 | 240.81 | 168.03 | 30.2% |
| 32 | 1024 | 281.19 | 206.69 | 26.5% |
| 128 | 0 | 250.04 | 169.41 | 32.2% |
| 128 | 1024 | 296.72 | 213.30 | 28.1% |

测量范围为普通预填充的 init_forward_metadata，含设备累计和与页表准备。每个计时段前后均同步设备，计时段内不强制逐次同步。

TencentOS Server 3.2，双卡 P800 OAM，驱动 5.0.21.43。Python 3.10.22，SGLang 0.5.14，PyTorch 2.9.0+cu128 经 torch_xmlir 适配，kunlun_ops 0.1.204，xspeedgate_ops 1.4.0，XCCL 3.1.8.1。

对应的回归测试见 [`test/test_kunlun_mixed_prefill.py`](https://github.com/QIW9/sglang-kunlun/blob/c86d48c9b1e92f869e3fdc37dc0d5de3ca89d04e/test/test_kunlun_mixed_prefill.py)。
