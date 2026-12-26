<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# bug: 分块或复用前缀时，分页预填充会让解码器看到后续 token

## Bug Description · 问题描述

**优先级 P0** · 复测基线 [`6b45561`](https://github.com/QIW9/sglang-kunlun/commit/6b45561853e4d140640b159d0393c95716668d1e) · [`sglang_kunlun/hooks/layers/attention/kunlun_backend.py`](https://github.com/QIW9/sglang-kunlun/blob/6b45561853e4d140640b159d0393c95716668d1e/sglang_kunlun/hooks/layers/attention/kunlun_backend.py)

HTTP 返回 200，但同一输入会随分块和批次改变输出。Qwen3-0.6B 的 512 token 样例预期 `[59604, 151645]`，分块 256 时串行多出句号，并发只得到 `[151645]`。启用 Radix 时，22 个样例各跑串行和并发，44 条中只有 30 条完全一致。

## Steps to Reproduce · 复现步骤

用于隔离其他故障的复现基线为 [`fix/kunlun-paged-kv-layout`](https://github.com/QIW9/sglang-kunlun/tree/48eea544d7a12d82e0cea78066994c4c489b9974)。

先在基线上应用 B2 以完成预热，省略显式后端。将 `MODEL` 导出为本地 Qwen3-0.6B 目录。以下命令关闭 Radix，并保留 8192 token 的分块预算。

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

在同一环境中运行以下客户端。批量 5 的输入共 7680 个 token，批量 6、8 则分别达到 9216、12288，超过单轮预填充预算。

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

也可设置 `--chunked-prefill-size 256`，或移除 `--disable-radix-cache` 后复用前缀。

## Expected Behavior · 预期行为

自回归查询只能读取前缀和当前块中截至自身的位置。三种批量的每一行都应返回 Paris 和 EOS。编码器和交叉注意力应保留非因果可见性。

## Additional Context · 补充信息

分页分支写死 `is_causal=False`，直接分支写死 `True`，两处都忽略了层设置。只在最后一行放置非零 V 的实卡算子测试，还复现了直接分支错误遮挡编码器和交叉注意力的问题。

判定依据是含 EOS 的完整 token ID 序列。并发调度会影响具体出错位置，下面的算子测试提供了不依赖调度的断言。

TencentOS Server 3.2，双卡 P800 OAM，驱动 5.0.21.43。Python 3.10.22，SGLang 0.5.14，PyTorch 2.9.0+cu128 经 torch_xmlir 适配，kunlun_ops 0.1.204，xspeedgate_ops 1.4.0，XCCL 3.1.8.1。

对应的回归测试见 [`test/test_kunlun_prefill_causality.py`](https://github.com/QIW9/sglang-kunlun/blob/17781e120407bd6f169657652243475038477718/test/test_kunlun_prefill_causality.py)。
