<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# bug: A cancelled health probe can leave its generation task and request state behind

## Bug Description

**Priority P1** · Baseline [`6b45561`](https://github.com/QIW9/sglang-kunlun/commit/6b45561853e4d140640b159d0393c95716668d1e) · [`sglang_kunlun/hooks/entrypoints/http_server.py`](https://github.com/QIW9/sglang-kunlun/blob/6b45561853e4d140640b159d0393c95716668d1e/sglang_kunlun/hooks/entrypoints/http_server.py)

The generation probe starts a child task. Cancellation while waiting can skip both child cancellation and removal of the matching request entry. Even on heartbeat success or timeout, requesting cancellation alone lets the handler return before asynchronous generator cleanup finishes.

## Steps to Reproduce

In a separate clean main checkout with this fork as `origin`, take just the new test from the fix and run it against the original handler.

```bash
git fetch origin fix/kunlun-health-probe-cleanup
git show fde402c0c98e9e4c9f62347659866898adc31f6b:test/test_kunlun_health_probe.py > test/test_kunlun_health_probe.py
python -m pytest -q test/test_kunlun_health_probe.py
```

The fixture suspends generation, waits until the child has started and cancels the outer request. Two more cases inject a scheduler heartbeat or allow the probe to time out.

## Expected Behavior

Propagate cancellation to the caller after the child has stopped. Remove only this probe’s state. Return 200 for a heartbeat and 503 with an unhealthy status for a timeout. Collect exceptions from failed tasks.

## Additional Context

The task lifetime can be reproduced without loading a model. An HTTP status alone cannot show whether asynchronous cleanup finished.

Keep an unrelated request alive and yield once in the generator’s finally block to distinguish requesting cancellation from completing cleanup.

TencentOS Server 3.2, two P800 OAM devices, driver 5.0.21.43. Python 3.10.22, SGLang 0.5.14, PyTorch 2.9.0+cu128 via torch_xmlir, kunlun_ops 0.1.204, xspeedgate_ops 1.4.0 and XCCL 3.1.8.1.

See the regression test in [`test/test_kunlun_health_probe.py`](https://github.com/QIW9/sglang-kunlun/blob/fde402c0c98e9e4c9f62347659866898adc31f6b/test/test_kunlun_health_probe.py).
