<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# bug: The standard launcher rejects the registered kunlun attention backend

## Bug Description

**Priority P0** · Baseline [`6b45561`](https://github.com/QIW9/sglang-kunlun/commit/6b45561853e4d140640b159d0393c95716668d1e) · [`sglang_kunlun/hooks/server_args.py`](https://github.com/QIW9/sglang-kunlun/blob/6b45561853e4d140640b159d0393c95716668d1e/sglang_kunlun/hooks/server_args.py)

With plugin discovery as documented, `python -m sglang.launch_server --attention-backend kunlun` exits with status 2 and `invalid choice: 'kunlun'`. The plugin launcher and runs omitting the explicit option get past parsing.

## Steps to Reproduce

Install the plugin and set `MODEL` to a local Qwen3-0.6B directory. Run the standard launcher.

```bash
source setup_env.sh
export XPU_VISIBLE_DEVICES=0,1 CUDA_VISIBLE_DEVICES=0,1
unset SGLANG_PLATFORM SGLANG_USE_XPU
python -m sglang.launch_server \
  --model-path "$MODEL" --host 127.0.0.1 --port 31027 \
  --tp-size 2 --context-length 4096 --max-running-requests 16 \
  --mem-fraction-static 0.35 --random-seed 42 --dtype float16 \
  --max-total-tokens 32768 --attention-backend kunlun --disable-overlap-schedule \
  --disable-cuda-graph --disable-radix-cache
```

Repeat with `sglang_kunlun.launch` as a control. To check the phase-specific flags, construct the parser with `ServerArgs.add_cli_args` and inspect the choices for `--prefill-attention-backend` and `--decode-attention-backend`.

## Expected Behavior

All three backend flags should accept the registered `kunlun` and `kunlun_dsv4` values and still reject unknown names.

## Additional Context

Platform initialization can happen after the CLI choices are built. The existing parser hook only added KV dtype aliases. The explicit launcher bypasses this failure and reaches the separate B2 warm-up issue on the baseline.

The failure occurs during argparse validation, before KV allocation. Inspect all three choices with `--help`, then launch with the same model directory.

TencentOS Server 3.2, two P800 OAM devices, driver 5.0.21.43. Python 3.10.22, SGLang 0.5.14, PyTorch 2.9.0+cu128 via torch_xmlir, kunlun_ops 0.1.204, xspeedgate_ops 1.4.0 and XCCL 3.1.8.1.

See the regression test in [`test/test_kunlun_attention_cli.py`](https://github.com/QIW9/sglang-kunlun/blob/9785864acab64f9c185783b6af0f44dbaa72f471/test/test_kunlun_attention_cli.py).
