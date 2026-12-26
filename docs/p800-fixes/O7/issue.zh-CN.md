<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# feature: 缩短空闲服务的生成式健康检查延迟

## Feature Description · 功能描述

**优先级 P2** · 复测基线 [`6b45561`](https://github.com/QIW9/sglang-kunlun/commit/6b45561853e4d140640b159d0393c95716668d1e) · [`sglang_kunlun/hooks/entrypoints/http_server.py`](https://github.com/QIW9/sglang-kunlun/blob/6b45561853e4d140640b159d0393c95716668d1e/sglang_kunlun/hooks/entrypoints/http_server.py)

探针收到第一个有效生成结果时立即唤醒。忙碌时仍允许其他请求的接收时间戳表明服务存活。保留超时、异常、取消和外部摘流处理，空流不得直接判为健康。

## Motivation / Use Case · 使用场景与动机

生成式探针创建单 token 任务后先固定等待一秒，增加就绪检测耗时。清理修复后的基线中，普通单 token 请求中位数为 38.52 ms，四个探针均约 1002 ms。需要保留通过真实生成检查模型的能力。

优化分支的对照基线为 [`fix/kunlun-health-probe-cleanup`](https://github.com/QIW9/sglang-kunlun/tree/fde402c0c98e9e4c9f62347659866898adc31f6b)。

基于包含 B16 和常规启动修复的集成分支，运行双卡 FP16 Qwen3-0.6B，关闭 overlap 和 Radix，启用解码图，监听回环地址 31027。在没有其他流量时执行下列脚本。每个端点调用 6 次，舍弃首轮，单位为毫秒。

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

## Additional Context · 补充信息

原报告 O7 只验证了正常响应。验收还应覆盖没有输出、生成异常、请求被取消、调度器忙碌和双 worker 摘流。

保持生成式检查开启，使用同一模型、相同启动参数和本地回环客户端，分开统计探针和普通单 token 生成。

TencentOS Server 3.2，双卡 P800 OAM，驱动 5.0.21.43。Python 3.10.22，SGLang 0.5.14，PyTorch 2.9.0+cu128 经 torch_xmlir 适配，kunlun_ops 0.1.204，xspeedgate_ops 1.4.0，XCCL 3.1.8.1。

对应的回归测试见 [`test/test_kunlun_health_probe.py`](https://github.com/QIW9/sglang-kunlun/blob/40ba2d6bd8071851f01a62ebc1170444493029b5/test/test_kunlun_health_probe.py)。
