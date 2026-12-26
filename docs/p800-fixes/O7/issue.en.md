<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# feature: Reduce idle-service latency for generation-based health checks

## Feature Description

**Priority P2** · Baseline [`6b45561`](https://github.com/QIW9/sglang-kunlun/commit/6b45561853e4d140640b159d0393c95716668d1e) · [`sglang_kunlun/hooks/entrypoints/http_server.py`](https://github.com/QIW9/sglang-kunlun/blob/6b45561853e4d140640b159d0393c95716668d1e/sglang_kunlun/hooks/entrypoints/http_server.py)

Wake the probe as soon as generation produces its first result. Retain the scheduler heartbeat fallback under load. Preserve timeout, exception, cancellation and drain handling. An empty stream alone should never count as healthy.

## Motivation / Use Case

A generation probe starts a one-token task and then waits a fixed second before checking for progress. On the cleanup baseline, a one-token request takes a median 38.52 ms and each probe takes roughly 1002 ms. Deployment checks still need to exercise model generation.

Compare the optimization against [`fix/kunlun-health-probe-cleanup`](https://github.com/QIW9/sglang-kunlun/tree/fde402c0c98e9e4c9f62347659866898adc31f6b).

Use an integrated checkout containing B16 and the startup fixes. Serve Qwen3-0.6B on two devices in FP16 with decode graphs enabled, overlap and Radix disabled, on loopback port 31027. Run the script without competing traffic. Call each endpoint six times, discard the first round and report milliseconds.

```python
import statistics
import time

import requests

s = requests.Session()
s.trust_env = False
base = "http://127.0.0.1:31027/"
times = {k: [] for k in ("ready", "health_forward", "health_generate", "health", "generate")}
for _ in range(6):
    for endpoint in times:
        start = time.perf_counter()
        if endpoint == "generate":
            r = s.post(base + endpoint, json={
                "input_ids": [0],
                "sampling_params": {"temperature": 0, "max_new_tokens": 1},
            }, timeout=10)
        else:
            r = s.get(base + endpoint, timeout=10)
        r.raise_for_status()
        times[endpoint].append(1000 * (time.perf_counter() - start))
for name, values in times.items():
    print(name, round(statistics.median(values[1:]), 2))
```

## Additional Context

The original O7 prototype covered normal responses. Acceptance also requires empty outputs, generator errors, cancellation, a busy scheduler and draining with two tokenizer workers.

Leave generation checks enabled. Keep the model, launch parameters and loopback client fixed and measure probes separately from ordinary one-token generation.

TencentOS Server 3.2, two P800 OAM devices, driver 5.0.21.43. Python 3.10.22, SGLang 0.5.14, PyTorch 2.9.0+cu128 via torch_xmlir, kunlun_ops 0.1.204, xspeedgate_ops 1.4.0 and XCCL 3.1.8.1.

See the regression test in [`test/test_kunlun_health_probe.py`](https://github.com/QIW9/sglang-kunlun/blob/40ba2d6bd8071851f01a62ebc1170444493029b5/test/test_kunlun_health_probe.py).
