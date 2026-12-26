<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# 双卡 P800 复测记录

[返回分支与模板索引](README.md) · [English](validation.en.md)

## 计数方法

服务矩阵使用 [`3a16380`](https://github.com/QIW9/sglang-kunlun/commit/3a16380fddad5adcfcbbdf2619b9998dac73c3c3)（B1–B13）。两个 P800 OAM 设备运行 SGLang 0.5.14，推理用 PyTorch 2.9.0+cu128 和 torch_xmlir。默认比较贪心解码的完整 token ID 序列，包含结束符。普通生成、压力测试和算子测试采用不同样本，下面各行不相加。后续专项列出对应提交，未覆盖的配置不作推断。

| 项目 | 结果 | 对照方法 |
| --- | --- | --- |
| 启动和服务存活 | 31/31 | 每组等到全部 worker 就绪，客户端任务完成，主动停机前服务进程仍存活 |
| 常规推理 | 1008/1012 | 23 组，每组 22 个输入，单发、并发各一次。对照 Transformers 的 FP32 CPU 结果 |
| 小池分配 | 288/288 | 6 组小池与大池对照，另加 eager 和 overlap 两组，每组 36 条 |
| 额外压力测试 | 222/222 | 相同请求在大小缓存池中的输出一致 |
| 图执行与 eager | 272/272 | 相同输入及固定生成长度，逐条比较 |
| 动态批次 | 510/510 | 切换批大小及捕获档位，核对参考序列 |
| 缓存周转 | 各 380/380 | 小池和 Radix 两组分别校验 |
| 自然停止及流式 | 57/57，8/8 | 1536 token 长输入拼批，另测四个输入的普通与流式输出、累积前缀和结束标记 |

两名 tokenizer worker 各自验证六个端点。摘流期间 `/ready` 返回 507，存活检查为 200，恢复后就绪检查为 200。XCCL 仍有设备索引查询和选环回退告警。主动结束进程组后，部分运行记录出现 watchdog 或被强制回收。存活计数以发送终止信号前为准，未验证所有配置都能优雅退出。

## 数值差异与复查

- **Qwen2.5-0.5B-Instruct**。256 和 8192 分块两组设备输出互相 44/44 一致。每组与 CPU 的两条差异都来自 `Once upon a time` 的单发和并发。固定相同前 9 个生成 token 后，CPU FP32 的候选 12163 和 572 相差 0.00580，P800 连续三次返回同分，选择 572。CPU 参考显式设 `repetition_penalty=1.0`。Qwen3-0.6B 和 Qwen3-4B 在上述常规用例中没有观察到差异。
- **混合调度**。[`7f3aeb4`](https://github.com/QIW9/sglang-kunlun/commit/7f3aeb440694b6a19b9803868722570457374c98) 在关闭 Radix、分块 256 时，混合组与关闭混合的 21 条对照仅 3 条一致。应用 [B20](B20/pr.zh-CN.md) 后为 21/21。启用 Radix 并保留默认分块预算另测 21/21。分段预填充只核对了算子。
- **同时启用 Radix 和 256 分块**。[`6c4d0d5`](https://github.com/QIW9/sglang-kunlun/commit/6c4d0d5a0496938f56799a8d8b1d9f6cfed51d39) 与 [`6848c70`](https://github.com/QIW9/sglang-kunlun/commit/6848c70cf15b2ac3878238e081e29ca4b617c80f) 使用相同混合调度，两轮对比各 21/21。开关混合调度有一条 72 token 续写在第 46 个 token 分歧。相同前缀下 CPU FP32 候选 308 和 279 相差 0.00667，CPU FP16 同分。额外打开返回概率选项后两组设备均选 308，未再次捕捉到该分歧。不能据此认定所有差异均由舍入导致。
- **随机 Qwen3MoE**。[`f9582d2`](https://github.com/QIW9/sglang-kunlun/commit/f9582d2cf43fb350fce956c6a00e9f299d0a264f) 使用随机权重、两层、8 个专家、top-2、FP16。TP2 的 eager、图和分块三组各 24 条输出互相一致，三组各有 18 条与 CPU FP32 匹配。TP1 与 CPU 为 20/24，与 TP2 为 22/24。该实验验证预热和生成，不能替代真实大型 MoE 或跨机专家并行验证。

## 如何阅读优化数据

[O7](O7/pr.zh-CN.md) 测的是本地空闲服务健康探针的响应时间。[O9](O9/pr.zh-CN.md) 测的是预填充元数据准备阶段。两个 Issue 均提供复测脚本。配置对照和微基准不直接代表整机生成吞吐。公开文档只记录必要配置和汇总结果，未上传原始服务日志、模型权重或本机路径。
