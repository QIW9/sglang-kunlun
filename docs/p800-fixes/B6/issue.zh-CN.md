# [Bug][P0] 解码实际只需 6 页，空闲 15 页时双卡服务仍报告显存耗尽并退出

## 问题描述

9 条请求同时解码，6 条需要新页。分配器把内核补齐到 16 行的读取需求当作最低可用容量，两卡均报 `Decode out of memory`，连接断开。此时日志仍显示 1920 个可用 token，按每页 128 个 token 计算还有 15 页。

## 复现步骤

使用 Qwen3-0.6B 的本地目录作为 `MODEL`。在基线上先应用 B2 让服务通过预热，省略显式后端参数以绕过 B1。使用 36 页的小池启动独立测试实例。

```bash
source setup_env.sh
unset SGLANG_PLATFORM SGLANG_USE_XPU
python -m sglang.launch_server \
  --model-path "$MODEL" --host 127.0.0.1 --port 31027 \
  --tp-size 2 --context-length 4096 --max-running-requests 16 \
  --mem-fraction-static 0.35 --random-seed 42 --dtype float16 \
  --max-total-tokens 4608 --page-size 128 --disable-overlap-schedule \
  --cuda-graph-max-bs-decode 16 --chunked-prefill-size 8192 --disable-radix-cache
```

向同一批次提交以下长度组合。此最小请求保留了实测的长度和采样参数，用重复 token 代替原始提示内容。

```python
import requests

response = requests.post(
    "http://127.0.0.1:31027/generate",
    json={
        "input_ids": [[42] * n for n in [256, 255, 255] * 3],
        "sampling_params": {"temperature": 0, "max_new_tokens": 20, "ignore_eos": True},
    },
    timeout=60,
)
response.raise_for_status()
assert len(response.json()) == 9
```

也可直接给 `alloc_decode` 传入 `seq_lens_cpu = [258, 257, 257] * 3`，并将空闲页数分别设为 6、15、16。

## 预期行为

空闲页至少有 6 页时，6 条跨页请求各占用一页，另外 3 条沿用原页。少于 6 页时应返回空结果并保留页表。

## 补充信息

直接调用分配器时，剩 6 页和 15 页都得到 `None`，剩 16 页才成功。端到端对照还包含 B3 的因果掩码修正，单独的分配器测试不依赖其他修复。

复测基线为 [`6b45561`](https://github.com/QIW9/sglang-kunlun/commit/6b45561853e4d140640b159d0393c95716668d1e)。测试环境为双卡 P800 OAM，驱动 5.0.21.43，SGLang 0.5.14，PyTorch 2.9.0 + torch_xmlir，kunlun_ops 0.1.204，xspeedgate_ops 1.4.0。
