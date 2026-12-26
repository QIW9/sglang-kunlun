<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# bug: Paged prefill exposes future tokens during chunking and prefix reuse

## Bug Description

**Priority P0** · Baseline [`6b45561`](https://github.com/QIW9/sglang-kunlun/commit/6b45561853e4d140640b159d0393c95716668d1e) · [`sglang_kunlun/hooks/layers/attention/kunlun_backend.py`](https://github.com/QIW9/sglang-kunlun/blob/6b45561853e4d140640b159d0393c95716668d1e/sglang_kunlun/hooks/layers/attention/kunlun_backend.py)

Requests return HTTP 200 but identical inputs can change with chunking and batch composition. A 512-token Qwen3-0.6B example should produce `[59604, 151645]`. With 256-token chunks, the serial run adds a period and a concurrent run returns only `[151645]`. With Radix enabled, only 30 of 44 outputs match across 22 prompts run serially and concurrently.

## Steps to Reproduce

Use this baseline to isolate the failure [`fix/kunlun-paged-kv-layout`](https://github.com/QIW9/sglang-kunlun/tree/48eea544d7a12d82e0cea78066994c4c489b9974).

Apply B2 to unblock warm-up and omit the backend flag. Export `MODEL` as a local Qwen3-0.6B directory. Start with Radix disabled and the default prefill budget of 8,192 tokens.

```bash
source setup_env.sh
export XPU_VISIBLE_DEVICES=0,1 CUDA_VISIBLE_DEVICES=0,1
unset SGLANG_PLATFORM SGLANG_USE_XPU
python -m sglang.launch_server \
  --model-path "$MODEL" --host 127.0.0.1 --port 31027 \
  --tp-size 2 --context-length 4096 --max-running-requests 16 \
  --mem-fraction-static 0.35 --random-seed 42 --dtype float16 \
  --max-total-tokens 32768 --page-size 128 --disable-overlap-schedule \
  --cuda-graph-max-bs-decode 16 --disable-radix-cache
```

Run this client in the same environment. Five inputs total 7,680 tokens. Batches of six and eight cross the budget at 9,216 and 12,288 tokens respectively.

```python
import os
import requests
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained(os.environ["MODEL"])
question = "What is the capital of France? Reply with only the city name."
text = tok.apply_chat_template(
    [{"role": "user", "content": question}],
    tokenize=False, add_generation_prompt=True, enable_thinking=False,
)
tail = tok.encode(text, add_special_tokens=False)
filler = tok.encode("This is a test sentence. ", add_special_tokens=False) * 400
ids = filler[:1536 - len(tail)] + tail
for batch in (5, 6, 8):
    response = requests.post(
        "http://127.0.0.1:31027/generate",
        json={"input_ids": [ids] * batch,
              "sampling_params": {"temperature": 0, "max_new_tokens": 16}},
        timeout=60,
    )
    response.raise_for_status()
    print(batch, [row["output_ids"] for row in response.json()])
```

Other triggers include `--chunked-prefill-size 256` or reusing prefixes after removing `--disable-radix-cache`.

## Expected Behavior

Autoregressive queries may see the prefix and their current chunk only through their own position. Every row in these batches should return Paris and EOS. Encoder and cross-attention layers should retain noncausal visibility.

## Additional Context

The paged branch hard-codes `is_causal=False` and the raw branch hard-codes `True`. Both ignore the layer setting. A device test with a single nonzero final value also reproduced improper masking of raw encoder and cross attention.

Compare full token ID sequences including EOS. Concurrency can change which rows fail. The operator test below makes the assertion independent of scheduling.

TencentOS Server 3.2, two P800 OAM devices, driver 5.0.21.43. Python 3.10.22, SGLang 0.5.14, PyTorch 2.9.0+cu128 via torch_xmlir, kunlun_ops 0.1.204, xspeedgate_ops 1.4.0 and XCCL 3.1.8.1.

See the regression test in [`test/test_kunlun_prefill_causality.py`](https://github.com/QIW9/sglang-kunlun/blob/17781e120407bd6f169657652243475038477718/test/test_kunlun_prefill_causality.py).
