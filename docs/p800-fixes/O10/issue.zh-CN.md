<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# feature: 减少每次内核调度时的 Python 签名解析

## Feature Description · 功能描述

**优先级 P2** · 对照基线 [`9649bfa`](https://github.com/QIW9/sglang-kunlun/commit/9649bfa73f7d7461b1a8e1d9c5f8c60c3f92eb63) · [`sglang_kunlun/kernels/kernel_ops.py`](https://github.com/QIW9/sglang-kunlun/blob/9f318acb21a3cdd7ca9dc496a1c6735593abde0d/sglang_kunlun/kernels/kernel_ops.py)

创建 launcher 时记录目标函数是否声明 grid。保留各次调用的 grid、显式参数和直接调用语义。

## Motivation / Use Case · 使用场景与动机

每次使用 `kernel[grid]` 都调用 inspect.signature 来判断是否传入 grid。相同函数的签名不变，重复反射会增加短调用的开销。

优化分支的对照基线为 [`fix/kunlun-moe-route-weights`](https://github.com/QIW9/sglang-kunlun/tree/9649bfa73f7d7461b1a8e1d9c5f8c60c3f92eb63)。

在已配置插件和运行时的干净工作区运行分支回归。

```bash
git fetch origin fix/kunlun-moe-route-weights perf/kunlun-kernel-launcher
git switch --detach origin/perf/kunlun-kernel-launcher
python -m pytest -q test/test_kunlun_kernel_launcher.py
```

在基线和本分支根目录各执行下方脚本。使用两个模拟函数，预热 1000 次，再取 9 轮、每轮 25000 次的每次调用耗时中位数，单位为微秒。

```python
import importlib.util
import statistics
import sys
import timeit
from pathlib import Path
from unittest.mock import MagicMock, patch

name = "bench_ops"
path = Path("sglang_kunlun/kernels/kernel_ops.py")
spec = importlib.util.spec_from_file_location(name, path)
ops = importlib.util.module_from_spec(spec)
with patch.dict(sys.modules, {
    name: ops,
    "xspeedgate_ops": MagicMock(),
    "sglang_kunlun.kernels.dsv4_torch_shim": MagicMock(),
}):
    spec.loader.exec_module(ops)

def plain(a, b, c, d, n, *, BLOCK):
    return n

def indexed(a, b, c, d, n, *, BLOCK, grid=None):
    return n, grid

for impl in (plain, indexed):
    k = ops.KernelLauncher("sample", impl)
    def launch():
        return (k[(8,)])(None, None, None, None, 8, BLOCK=128)

    for _ in range(1000):
        launch()
    times = timeit.repeat(launch, number=25000, repeat=9)
    print(impl.__name__, round(statistics.median(times) * 1e6 / 25000, 3), launch(),flush=True)
```

## Additional Context · 补充信息

重点检查两个已取出的不同 grid 包装函数是否互相干扰。

重点检查两个已取出的不同 grid 包装函数是否互相干扰。

TencentOS Server 3.2，双卡 P800 OAM，驱动 5.0.21.43。Python 3.10.22，SGLang 0.5.14，PyTorch 2.9.0+cu128 经 torch_xmlir 适配，kunlun_ops 0.1.204，xspeedgate_ops 1.4.0，XCCL 3.1.8.1。

对应的回归测试见 [`test/test_kunlun_kernel_launcher.py`](https://github.com/QIW9/sglang-kunlun/blob/9f318acb21a3cdd7ca9dc496a1c6735593abde0d/test/test_kunlun_kernel_launcher.py)。
