<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# bug: Two tokenizer workers lose readiness, forward health and instance information routes

## Bug Description

**Priority P1** · Baseline [`6b45561`](https://github.com/QIW9/sglang-kunlun/commit/6b45561853e4d140640b159d0393c95716668d1e) · [`sglang_kunlun/hooks/entrypoints/http_server.py`](https://github.com/QIW9/sglang-kunlun/blob/6b45561853e4d140640b159d0393c95716668d1e/sglang_kunlun/hooks/entrypoints/http_server.py)

With two tokenizer workers, `/ready`, `/health_forward` and `/get_instance_info` return 404. Both `/health` and `/v1/models` return 200, and 44/44 generations match. Gateways relying on the missing routes cannot assess readiness or discover the instance.

## Steps to Reproduce

Use this baseline to isolate the failure [`integration/p800-core`](https://github.com/QIW9/sglang-kunlun/tree/c63ca664e4bf7d3c26849a24874c94abe7724b86).

Apply B2 or use `integration/p800-core`, which contains B1, B2, B3 and B6. Set `MODEL` to a Qwen3-0.6B directory and start an isolated two-worker server.

```bash
source setup_env.sh
export XPU_VISIBLE_DEVICES=0,1 CUDA_VISIBLE_DEVICES=0,1
unset SGLANG_PLATFORM SGLANG_USE_XPU
export AIAK_STOP_SIGNAL_DIR="$(mktemp -d)/stop"
python -m sglang.launch_server \
  --model-path "$MODEL" --host 127.0.0.1 --port 31027 \
  --tp-size 2 --context-length 4096 --max-running-requests 16 \
  --mem-fraction-static 0.35 --random-seed 42 --dtype float16 \
  --max-total-tokens 32768 --page-size 128 --disable-overlap-schedule \
  --cuda-graph-max-bs-decode 16 --disable-radix-cache --tokenizer-worker-num 2
```

Wait for both processes to finish warm-up, then query the routes from another shell. Repeat with one worker as a control.

```bash
for path in health ready health_forward health_generate get_instance_info v1/models
do
  curl -sS -o /dev/null -w "$path %{http_code}\n" "http://127.0.0.1:31027/$path"
done
```

## Expected Behavior

All workers should expose the same routes after warm-up. Writing `stop` to the test signal file should change `/ready` to 507 while `/health` stays at 200. Removing the signal should restore readiness.

## Additional Context

Uvicorn workers reimport the app, losing routes installed only in the parent. The standard entry point leaves the platform variables unset and the explicit launcher clears them in spawned children. The original finder was therefore missing. A worker still in Starting may briefly return 503.

Generation requests still succeed, so generation-only tests cannot detect missing readiness routes.

TencentOS Server 3.2, two P800 OAM devices, driver 5.0.21.43. Python 3.10.22, SGLang 0.5.14, PyTorch 2.9.0+cu128 via torch_xmlir, kunlun_ops 0.1.204, xspeedgate_ops 1.4.0 and XCCL 3.1.8.1.

See the regression test in [`test/test_kunlun_worker_routes.py`](https://github.com/QIW9/sglang-kunlun/blob/9e5d3e318d9ff6ae24d06bf0d245989802ebc179/test/test_kunlun_worker_routes.py).
