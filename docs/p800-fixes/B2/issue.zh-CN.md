# [Bug][P0] 等维 K/V 缓存在首次写入时被 reshape_and_cache 拒绝

## 问题描述

Qwen3-0.6B 双卡加载完成后，两端在第一次 forward 时报 `Tensor key_cache has wrong dim! Expected 4`。等维 K/V 被分配为三维，而写入和分页读取要求四维。现有异维缓存按 token 展平后还会混淆头和页内偏移，分配器传入 `mamba_indices` 时卸载直接抛出 TypeError。

## 复现步骤

将 `MODEL` 指向本地 Qwen3-0.6B。使用插件入口绕开标准启动器的参数解析问题。

```bash
source setup_env.sh
unset SGLANG_PLATFORM SGLANG_USE_XPU
python -m sglang_kunlun.launch \
  --model-path "$MODEL" --host 127.0.0.1 --port 31027 \
  --tp-size 2 --context-length 4096 --max-running-requests 16 \
  --mem-fraction-static 0.35 --random-seed 42 --dtype float16 \
  --max-total-tokens 32768 --attention-backend kunlun --disable-overlap-schedule \
  --disable-cuda-graph --disable-radix-cache
```

观察两端的首次写入。再构造两层、4 个头、K/V 维度 128/64 的池，将不同值写到槽位 128、255、256 后调用分配器的 `get_cpu_copy`，核对每个头的内容。

## 预期行为

等维和异维缓存都应按页提供四维张量，保留第 0 页。卸载和回填应逐层保留指定槽位的所有头，不改动其他槽位。

## 补充信息

每页 128 个 token 时，原等维缓存为 `[32896, 4, 128]`，期望为 `[257, 4, 128, 128]`，总元素数相同。与上游 [#36](https://github.com/baidu-baige/sglang-kunlun/issues/36) 中第二个问题相关。此处复测的是 main 和 P800。

复测基线为 [`6b45561`](https://github.com/QIW9/sglang-kunlun/commit/6b45561853e4d140640b159d0393c95716668d1e)。测试环境为双卡 P800 OAM，驱动 5.0.21.43，SGLang 0.5.14，PyTorch 2.9.0 + torch_xmlir，kunlun_ops 0.1.204，xspeedgate_ops 1.4.0。
