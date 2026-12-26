<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# bug: DeepSeek V4 半精度 KV 的 token 和页字节数只有实际值的一半

## Bug Description · 问题描述

**优先级 P1** · 复测基线 [`6b45561`](https://github.com/QIW9/sglang-kunlun/commit/6b45561853e4d140640b159d0393c95716668d1e) · [`sglang_kunlun/hooks/mem_cache/deepseek_v4_memory_pool.py`](https://github.com/QIW9/sglang-kunlun/blob/6b45561853e4d140640b159d0393c95716668d1e/sglang_kunlun/hooks/mem_cache/deepseek_v4_memory_pool.py)

使用 FP16 或 BF16 缓存时，`get_bytes_per_token()` 和 `bytes_per_page_padded` 分别给出 512 与 65536。直接测量设备张量得到 1024 与 131072 字节。按该值建立的字节型主机镜像每行只能容纳半页。

## Steps to Reproduce · 复现步骤

在 main 上加载插件，创建含 2 层、每页 128 个 token 的池，比较元数据与实际页大小。为分别查看两个 dtype 在修复前的输出，可先注释最后一行断言。

```python
import torch
from sglang.srt.plugins import load_plugins

load_plugins()
from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4SingleKVPool

for dtype in (torch.float16, torch.bfloat16):
    pool = DeepSeekV4SingleKVPool(256, 128, dtype, 448, 64, 2, "cuda", False)
    page = pool.kv_buffer[0][0]
    print(dtype, pool.get_bytes_per_token(), pool.bytes_per_page_padded,
          page.nbytes // 128, page.nbytes)
    assert pool.get_bytes_per_token() * 128 == pool.bytes_per_page_padded == page.nbytes
```

再用 `DeepSeekV4PagedHostPool` 的 `page_first_direct` 布局，核对 `item_bytes` 是否等于每层一整页的 `nbytes`。完整构造和复制方法见下方回归测试。

## Expected Behavior · 预期行为

448 个 NoPE 元素加 64 个 RoPE 元素形成每个 token 的 512 个半精度元素。每个元素 2 字节，应上报 1024 字节每 token、131072 字节每页。设备张量应继续保持 `[3, 65536]` 个元素，包含保留页。

## Additional Context · 补充信息

与上游 [#54](https://github.com/baidu-baige/sglang-kunlun/issues/54) 和 [#55](https://github.com/baidu-baige/sglang-kunlun/pull/55) 的每页计量问题相关。这里在 main 同时检查每个 token 的返回值。复现依据是内存尺寸和主机镜像容量，没有推断完整模型一定崩溃。

每页有 65536 个半精度元素，主机镜像使用 uint8。主机每行必须预留 131072 个字节。

TencentOS Server 3.2，双卡 P800 OAM，驱动 5.0.21.43。Python 3.10.22，SGLang 0.5.14，PyTorch 2.9.0+cu128 经 torch_xmlir 适配，kunlun_ops 0.1.204，xspeedgate_ops 1.4.0，XCCL 3.1.8.1。

对应的回归测试见 [`test/test_kunlun_dsv4_page_bytes.py`](https://github.com/QIW9/sglang-kunlun/blob/56943bcb3e1d15ebf66b20dc7aa83e22979b700d/test/test_kunlun_dsv4_page_bytes.py)。
