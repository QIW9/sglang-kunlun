<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# bug: SGLang 0.5.14 向普通 MLA 缓存池传入 index_head_dim=None 导致初始化失败

## Bug Description · 问题描述

**优先级 P1** · 复测基线 [`48eea54`](https://github.com/QIW9/sglang-kunlun/commit/48eea544d7a12d82e0cea78066994c4c489b9974) · [`sglang_kunlun/hooks/mem_cache/kunlun_pools.py`](https://github.com/QIW9/sglang-kunlun/blob/48eea544d7a12d82e0cea78066994c4c489b9974/sglang_kunlun/hooks/mem_cache/kunlun_pools.py)

SGLang 的外部平台缓存池工厂在没有 DSA 索引时仍会传递 `index_head_dim=None`。昆仑普通 MLA 缓存池继承的构造函数没有这个关键字。缩小的 DeepSeek-V2-Lite-Chat 配置在预热前就报错 `TypeError: MLATokenToKVPool.__init__() got an unexpected keyword argument 'index_head_dim'`。

## Steps to Reproduce · 复现步骤

用于隔离其他故障的复现基线为 [`fix/kunlun-paged-kv-layout`](https://github.com/QIW9/sglang-kunlun/tree/48eea544d7a12d82e0cea78066994c4c489b9974)。

在干净的临时工作区中使用已配置昆仑运行时的 Python，确保插件从该工作区导入。以下命令假设 origin 指向此 fork，检出基线后只复制回归测试。

```bash
git fetch origin fix/kunlun-paged-kv-layout fix/kunlun-mla-pool-init
git switch --detach origin/fix/kunlun-paged-kv-layout
git show origin/fix/kunlun-mla-pool-init:test/test_kunlun_mla_init.py > test/test_kunlun_mla_init.py
python -m pytest -q test/test_kunlun_mla_init.py
```

先在模拟基类上对比省略关键字和显式传入 None，再通过平台注册入口创建两层 BF16 缓存池，设置容量 256、页大小 128、KV 低秩维度 512、RoPE 维度 64。修复前显式 None 和设备构造用例失败，另两项通过。

## Expected Behavior · 预期行为

省略参数和传入 None 应得到相同的普通 MLA 缓存池。非空索引维度应明确要求使用 DSA 池。其他不支持的关键字仍应由基类报错。

## Additional Context · 补充信息

这条路径由平台的 `get_mla_kv_pool_cls()` 选中。模拟测试可在 CPU 上检查参数转发，设备测试负责核实平台返回的类和实际分配的缓冲区。

只用省略参数的方式直接构造基类会漏掉该问题。显式传入 None 与平台工厂的调用一致。

TencentOS Server 3.2，双卡 P800 OAM，驱动 5.0.21.43。Python 3.10.22，SGLang 0.5.14，PyTorch 2.9.0+cu128 经 torch_xmlir 适配，kunlun_ops 0.1.204，xspeedgate_ops 1.4.0，XCCL 3.1.8.1。

对应的回归测试见 [`test/test_kunlun_mla_init.py`](https://github.com/QIW9/sglang-kunlun/blob/0031e48cc00f9e773b3c3bea2a4d89d976d4f434/test/test_kunlun_mla_init.py)。
