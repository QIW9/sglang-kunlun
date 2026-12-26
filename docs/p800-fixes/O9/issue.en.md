<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# feature: Remove duplicate length calculations and synchronization from prefill setup

## Feature Description

**Priority P2** · Baseline [`6b45561`](https://github.com/QIW9/sglang-kunlun/commit/6b45561853e4d140640b159d0393c95716668d1e) · [`sglang_kunlun/hooks/layers/attention/kunlun_backend.py`](https://github.com/QIW9/sglang-kunlun/blob/6b45561853e4d140640b159d0393c95716668d1e/sglang_kunlun/hooks/layers/attention/kunlun_backend.py)

Build INT32 cumulative offsets from the scheduler’s host lengths without blocking on a device copy. Share read-only query and KV offsets when there is no prefix. Build distinct offsets when a prefix is present. Keep batches independent.

## Motivation / Use Case

The scheduler already supplies CPU lengths. The general attention backend copies a host tensor into another tensor, builds query offsets twice and synchronously reads back KV offsets already computed on the host. This work repeats for each prefill chunk.

Compare the optimization against [`fix/kunlun-mixed-batch-metadata`](https://github.com/QIW9/sglang-kunlun/tree/9557b94446119a8316a4442588ca0852ca18a91a).

Use the same idle P800 for the baseline and optimized branches. Point the plugin to each checkout. Warm up 45 times per shape, then measure nine blocks of 150 calls. Run separate baseline, optimized, optimized and baseline processes. Take the median of 18 block means per version. With prefix 1024, rows whose index modulo three is one still use zero prefix.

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

## Additional Context

The baseline contains the B20 mixed and split prefill correction. The table gives microseconds per metadata initialization. The benchmark also checks the complete host and device cumulative vectors.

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

The measurement covers ordinary prefill init_forward_metadata, including device cumulative sums and page table preparation. Synchronize before and after each timed block without forcing a synchronization between calls.

TencentOS Server 3.2, two P800 OAM devices, driver 5.0.21.43. Python 3.10.22, SGLang 0.5.14, PyTorch 2.9.0+cu128 via torch_xmlir, kunlun_ops 0.1.204, xspeedgate_ops 1.4.0 and XCCL 3.1.8.1.

See the regression test in [`test/test_kunlun_mixed_prefill.py`](https://github.com/QIW9/sglang-kunlun/blob/c86d48c9b1e92f869e3fdc37dc0d5de3ca89d04e/test/test_kunlun_mixed_prefill.py).
