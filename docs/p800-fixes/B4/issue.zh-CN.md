<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# bug: 两个 tokenizer worker 下就绪、前向健康和实例信息路由返回 404

## Bug Description · 问题描述

**优先级 P1** · 复测基线 [`6b45561`](https://github.com/QIW9/sglang-kunlun/commit/6b45561853e4d140640b159d0393c95716668d1e) · [`sglang_kunlun/hooks/entrypoints/http_server.py`](https://github.com/QIW9/sglang-kunlun/blob/6b45561853e4d140640b159d0393c95716668d1e/sglang_kunlun/hooks/entrypoints/http_server.py)

使用两个 tokenizer worker 时，`/ready`、`/health_forward` 和 `/get_instance_info` 都返回 404。`/health` 和 `/v1/models` 仍返回 200，生成结果 44/44 正确。依赖这些路由的网关无法判断实例是否可用。

## Steps to Reproduce · 复现步骤

用于隔离其他故障的复现基线为 [`integration/p800-core`](https://github.com/QIW9/sglang-kunlun/tree/c63ca664e4bf7d3c26849a24874c94abe7724b86)。

先应用 B2，或使用已合并 B1、B2、B3、B6 的 `integration/p800-core`。设置 `MODEL` 为 Qwen3-0.6B 目录，在独立实例中启动两个 worker。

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

等待两个进程各自完成预热，再从另一终端请求各路由。将 worker 数改为 1 重复检查。

```bash
for path in health ready health_forward health_generate get_instance_info v1/models
do
  curl -sS -o /dev/null -w "$path %{http_code}\n" "http://127.0.0.1:31027/$path"
done
```

## Expected Behavior · 预期行为

所有 worker 在就绪后都提供相同的路由。向本次测试的停止信号文件写入 `stop` 时，`/ready` 应返回 507，`/health` 继续返回 200。移除信号应恢复就绪。

## Additional Context · 补充信息

父进程安装的路由不会被重新导入应用的 uvicorn worker 继承。标准入口不预设平台变量，显式入口的子进程又会主动清除这些变量，原 finder 因此未注册。启动过程中处于 Starting 状态的 worker 可以暂时返回 503。

同一服务的生成请求仍然成功，单靠生成测试无法发现就绪路由缺失。

TencentOS Server 3.2，双卡 P800 OAM，驱动 5.0.21.43。Python 3.10.22，SGLang 0.5.14，PyTorch 2.9.0+cu128 经 torch_xmlir 适配，kunlun_ops 0.1.204，xspeedgate_ops 1.4.0，XCCL 3.1.8.1。

对应的回归测试见 [`test/test_kunlun_worker_routes.py`](https://github.com/QIW9/sglang-kunlun/blob/9e5d3e318d9ff6ae24d06bf0d245989802ebc179/test/test_kunlun_worker_routes.py)。
