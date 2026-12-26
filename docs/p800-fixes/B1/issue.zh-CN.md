<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# bug: 标准入口拒绝显式指定已注册的 kunlun 后端

## Bug Description · 问题描述

**优先级 P0** · 复测基线 [`6b45561`](https://github.com/QIW9/sglang-kunlun/commit/6b45561853e4d140640b159d0393c95716668d1e) · [`sglang_kunlun/hooks/server_args.py`](https://github.com/QIW9/sglang-kunlun/blob/6b45561853e4d140640b159d0393c95716668d1e/sglang_kunlun/hooks/server_args.py)

按 README 的方式通过已安装的插件发现平台，执行 `python -m sglang.launch_server --attention-backend kunlun` 时，解析器以状态码 2 退出，并提示 `invalid choice: 'kunlun'`。插件入口和省略该参数的启动流程能继续执行，两个入口的行为不一致。

## Steps to Reproduce · 复现步骤

在已安装插件的环境里，将 `MODEL` 设为本地 Qwen3-0.6B 目录，执行下列命令。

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

在同一环境中将入口改为 `sglang_kunlun.launch` 作为对照。也可只构造 `ServerArgs.add_cli_args` 解析器，分别检查 `--prefill-attention-backend` 和 `--decode-attention-backend` 的候选值。

## Expected Behavior · 预期行为

标准入口应接受已注册的 `kunlun` 和 `kunlun_dsv4`，通用、预填充和解码参数的候选值应一致。未知选项仍须报错。

## Additional Context · 补充信息

平台初始化可能晚于参数表构建。此前插件在参数构建后只补充了 KV 精度别名。基线显式入口会绕过这一处拒绝，随后在预热时遇到独立问题 B2。

错误发生在 argparse 解析时，此时尚未分配 KV 缓存。可先用 `--help` 检查三组选项，再用相同模型目录启动。

TencentOS Server 3.2，双卡 P800 OAM，驱动 5.0.21.43。Python 3.10.22，SGLang 0.5.14，PyTorch 2.9.0+cu128 经 torch_xmlir 适配，kunlun_ops 0.1.204，xspeedgate_ops 1.4.0，XCCL 3.1.8.1。

对应的回归测试见 [`test/test_kunlun_attention_cli.py`](https://github.com/QIW9/sglang-kunlun/blob/9785864acab64f9c185783b6af0f44dbaa72f471/test/test_kunlun_attention_cli.py)。
