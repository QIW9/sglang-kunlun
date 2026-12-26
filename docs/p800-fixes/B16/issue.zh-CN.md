<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# bug: 取消健康检查时生成任务和请求状态可能残留

## Bug Description · 问题描述

**优先级 P1** · 复测基线 [`6b45561`](https://github.com/QIW9/sglang-kunlun/commit/6b45561853e4d140640b159d0393c95716668d1e) · [`sglang_kunlun/hooks/entrypoints/http_server.py`](https://github.com/QIW9/sglang-kunlun/blob/6b45561853e4d140640b159d0393c95716668d1e/sglang_kunlun/hooks/entrypoints/http_server.py)

生成式健康检查会启动一个子任务。请求在等待期间被取消时，原有退出路径可能没有取消子任务或删除对应请求记录。心跳成功和超时路径中，即使已经发起取消，处理函数也会在生成器的异步清理完成前返回。

## Steps to Reproduce · 复现步骤

在以 main 为基线的独立干净工作区执行以下命令，`origin` 指向 fork。仅从修复提交取出新增测试，执行时保留原处理函数。

```bash
git fetch origin fix/kunlun-health-probe-cleanup
git show fde402c0c98e9e4c9f62347659866898adc31f6b:test/test_kunlun_health_probe.py > test/test_kunlun_health_probe.py
python -m pytest -q test/test_kunlun_health_probe.py
```

测试用可控的异步生成器挂起子任务，收到已开始信号后取消外层请求。另两项分别发送调度器心跳和等待超时。

## Expected Behavior · 预期行为

取消应传播给调用者，子任务在返回前结束，移除本次请求的状态且保留其他记录。心跳时返回 200，超时时返回 503 并标为不健康。子任务异常应被收集。

## Additional Context · 补充信息

不需要运行模型即可复现任务生命周期问题。只看 HTTP 状态码看不出子任务是否已完成清理。

复现时保留一个无关请求，在生成器的 finally 中异步让出一次执行权，以区分发起取消和完成清理。

TencentOS Server 3.2，双卡 P800 OAM，驱动 5.0.21.43。Python 3.10.22，SGLang 0.5.14，PyTorch 2.9.0+cu128 经 torch_xmlir 适配，kunlun_ops 0.1.204，xspeedgate_ops 1.4.0，XCCL 3.1.8.1。

对应的回归测试见 [`test/test_kunlun_health_probe.py`](https://github.com/QIW9/sglang-kunlun/blob/fde402c0c98e9e4c9f62347659866898adc31f6b/test/test_kunlun_health_probe.py)。
