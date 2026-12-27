<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# P800 修复与复测 · P800 fixes and validation

[全部修复 · All fixes](https://github.com/QIW9/sglang-kunlun/tree/integration/p800-bugfixes) · [核心修复 · Core](https://github.com/QIW9/sglang-kunlun/tree/integration/p800-core) · [含可选优化 · With optimizations](https://github.com/QIW9/sglang-kunlun/tree/integration/p800-optimizations) · [修复对比 · Fixes diff](https://github.com/QIW9/sglang-kunlun/compare/6b45561853e4d140640b159d0393c95716668d1e...ee20933f47a95f500ab43bd4e9f3ff01c2015f4d)

共 25 项修复、6 项优化和 124 份中英文描述。点击表内编号对应的链接可查看 Issue、PR、分支差异和提交。每个分支可以按表中基线独立评审。

This index contains 25 fixes, 6 optional enhancements and 124 Chinese and English drafts. Use the listed base to review each topic independently.

复测基线为 [`6b45561`](https://github.com/QIW9/sglang-kunlun/commit/6b45561853e4d140640b159d0393c95716668d1e)，审计版本为 [`9244e1a`](https://github.com/QIW9/sglang-kunlun/commit/9244e1aa2095765f715dd6e762f8926943249657)。两者之间只有文档变动。B1 至 B6 沿用原报告的编号，其余编号用于本次复测。优先处理影响输出正确性或服务可用性的内核路径。P0 表示启动失败、服务退出或已观测到静默数据错误，P1 表示特定配置或接口受影响。P2 表示已有量化结果的可选优化。

The retest baseline differs from the audited version only in documentation. B1–B6 retain the audit IDs. Later IDs are local to this review. P0 covers startup failures, serving exits and observed silent errors. P1 covers failures limited to specific settings or APIs. P2 denotes measured, optional optimizations.

每行提供两种语言各一份 Issue 和 PR 描述。标题取文件的一级标题。填写 [Bug Report 表单](../../.github/ISSUE_TEMPLATE/002_bug_report.yaml) 时将四节内容分别粘贴到对应字段。优化采用 [Feature Request 表单](../../.github/ISSUE_TEMPLATE/001_feature_request.yaml) 的三个字段。[PR 模板](../../.github/PULL_REQUEST_TEMPLATE.md) 中的 `FIX #xxxx` 以注释保留，正式提交时换成目标仓库分配的编号。B2 和 B8 另列已有上游讨论，提交前需核对范围。此处提供描述和分支，未在 fork 或上游创建 Issue 或 PR。

Each row links separate Chinese and English issue and PR drafts. Use the first heading as the title, then copy the four bug fields, the three feature request fields or the PR body. Replace the commented `FIX #xxxx` with a real target issue when assigned. Check the existing upstream discussions linked from B2 and B8 before filing. No issues or pull requests were opened on the fork or upstream.

## 原报告中已复现的故障 · Confirmed audit findings

| ID | 问题 · Finding | Issue | PR | 基线 · Base | 提交 · Commit | 分支差异 · Diff |
| --- | --- | --- | --- | --- | --- | --- |
| B3 · P0 | 预填充因果掩码 · Prefill causality | [中文](B3/issue.zh-CN.md) · [EN](B3/issue.en.md) | [中文](B3/pr.zh-CN.md) · [EN](B3/pr.en.md) | [main](https://github.com/QIW9/sglang-kunlun/tree/main) | [`17781e1`](https://github.com/QIW9/sglang-kunlun/commit/17781e120407bd6f169657652243475038477718) | [`fix/kunlun-prefill-causality`](https://github.com/QIW9/sglang-kunlun/compare/main...fix/kunlun-prefill-causality) |
| B6 · P0 | 解码误报耗尽 · False decode OOM | [中文](B6/issue.zh-CN.md) · [EN](B6/issue.en.md) | [中文](B6/pr.zh-CN.md) · [EN](B6/pr.en.md) | [main](https://github.com/QIW9/sglang-kunlun/tree/main) | [`363f42c`](https://github.com/QIW9/sglang-kunlun/commit/363f42cb4ced26c360ee8abc10a733d0d71cfbd2) | [`fix/kunlun-decode-page-tail`](https://github.com/QIW9/sglang-kunlun/compare/main...fix/kunlun-decode-page-tail) |
| B2 · P0 | MHA 页布局与卸载 · Page layout and offload | [中文](B2/issue.zh-CN.md) · [EN](B2/issue.en.md) | [中文](B2/pr.zh-CN.md) · [EN](B2/pr.en.md) | [main](https://github.com/QIW9/sglang-kunlun/tree/main) | [`48eea54`](https://github.com/QIW9/sglang-kunlun/commit/48eea544d7a12d82e0cea78066994c4c489b9974) | [`fix/kunlun-paged-kv-layout`](https://github.com/QIW9/sglang-kunlun/compare/main...fix/kunlun-paged-kv-layout) |
| B1 · P0 | 启动参数 · Backend CLI | [中文](B1/issue.zh-CN.md) · [EN](B1/issue.en.md) | [中文](B1/pr.zh-CN.md) · [EN](B1/pr.en.md) | [main](https://github.com/QIW9/sglang-kunlun/tree/main) | [`9785864`](https://github.com/QIW9/sglang-kunlun/commit/9785864acab64f9c185783b6af0f44dbaa72f471) | [`fix/kunlun-attention-cli`](https://github.com/QIW9/sglang-kunlun/compare/main...fix/kunlun-attention-cli) |
| B5 · P1 | 半精度 KV 转换 · Mixed KV dtypes | [中文](B5/issue.zh-CN.md) · [EN](B5/issue.en.md) | [中文](B5/pr.zh-CN.md) · [EN](B5/pr.en.md) | [Core](https://github.com/QIW9/sglang-kunlun/tree/integration/p800-core) | [`a82448c`](https://github.com/QIW9/sglang-kunlun/commit/a82448c2ef1fecc5d753829a37ad5d54e91d7c96) | [`fix/kunlun-mixed-kv-dtype`](https://github.com/QIW9/sglang-kunlun/compare/integration/p800-core...fix/kunlun-mixed-kv-dtype) |
| B4 · P1 | 多 worker 路由 · Worker routes | [中文](B4/issue.zh-CN.md) · [EN](B4/issue.en.md) | [中文](B4/pr.zh-CN.md) · [EN](B4/pr.en.md) | [main](https://github.com/QIW9/sglang-kunlun/tree/main) | [`9e5d3e3`](https://github.com/QIW9/sglang-kunlun/commit/9e5d3e318d9ff6ae24d06bf0d245989802ebc179) | [`fix/kunlun-tokenizer-worker-routes`](https://github.com/QIW9/sglang-kunlun/compare/main...fix/kunlun-tokenizer-worker-routes) |

## 复测期间新增 · Additional findings

| ID | 问题 · Finding | Issue | PR | 基线 · Base | 提交 · Commit | 分支差异 · Diff |
| --- | --- | --- | --- | --- | --- | --- |
| B7 · P0 | V 写入静默错误 · Value padding | [中文](B7/issue.zh-CN.md) · [EN](B7/issue.en.md) | [中文](B7/pr.zh-CN.md) · [EN](B7/pr.en.md) | [B2](https://github.com/QIW9/sglang-kunlun/tree/fix/kunlun-paged-kv-layout) | [`0f3b2a8`](https://github.com/QIW9/sglang-kunlun/commit/0f3b2a8656ab332355f7a6eb5281f44721a447cb) | [`fix/kunlun-kv-value-padding`](https://github.com/QIW9/sglang-kunlun/compare/fix/kunlun-paged-kv-layout...fix/kunlun-kv-value-padding) |
| B20 · P0 | 混合批次丢失历史 · Mixed prefill offsets | [中文](B20/issue.zh-CN.md) · [EN](B20/issue.en.md) | [中文](B20/pr.zh-CN.md) · [EN](B20/pr.en.md) | [B13](https://github.com/QIW9/sglang-kunlun/tree/fix/kunlun-shared-kv-prefill) | [`9557b94`](https://github.com/QIW9/sglang-kunlun/commit/9557b94446119a8316a4442588ca0852ca18a91a) | [`fix/kunlun-mixed-batch-metadata`](https://github.com/QIW9/sglang-kunlun/compare/fix/kunlun-shared-kv-prefill...fix/kunlun-mixed-batch-metadata) |
| B15 · P0 | 路由权重 · Unnormalized weights | [中文](B15/issue.zh-CN.md) · [EN](B15/issue.en.md) | [中文](B15/pr.zh-CN.md) · [EN](B15/pr.en.md) | [main](https://github.com/QIW9/sglang-kunlun/tree/main) | [`9649bfa`](https://github.com/QIW9/sglang-kunlun/commit/9649bfa73f7d7461b1a8e1d9c5f8c60c3f92eb63) | [`fix/kunlun-moe-route-weights`](https://github.com/QIW9/sglang-kunlun/compare/main...fix/kunlun-moe-route-weights) |
| B17 · P0 | 非分组门控 · Softmax and sigmoid top-k | [中文](B17/issue.zh-CN.md) · [EN](B17/issue.en.md) | [中文](B17/pr.zh-CN.md) · [EN](B17/pr.en.md) | [B14](https://github.com/QIW9/sglang-kunlun/tree/fix/kunlun-moe-gate-dispatch) | [`762f783`](https://github.com/QIW9/sglang-kunlun/commit/762f7835dae2d895403915a7eeafd97235238c49) | [`fix/kunlun-moe-topk-stubs`](https://github.com/QIW9/sglang-kunlun/compare/fix/kunlun-moe-gate-dispatch...fix/kunlun-moe-topk-stubs) |
| B8 · P1 | DeepSeek V4 字节数 · Token and page bytes | [中文](B8/issue.zh-CN.md) · [EN](B8/issue.en.md) | [中文](B8/pr.zh-CN.md) · [EN](B8/pr.en.md) | [main](https://github.com/QIW9/sglang-kunlun/tree/main) | [`56943bc`](https://github.com/QIW9/sglang-kunlun/commit/56943bcb3e1d15ebf66b20dc7aa83e22979b700d) | [`fix/kunlun-dsv4-kv-byte-counts`](https://github.com/QIW9/sglang-kunlun/compare/main...fix/kunlun-dsv4-kv-byte-counts) |
| B9 · P1 | 跨页移动 · KV copy | [中文](B9/issue.zh-CN.md) · [EN](B9/issue.en.md) | [中文](B9/pr.zh-CN.md) · [EN](B9/pr.en.md) | [B2](https://github.com/QIW9/sglang-kunlun/tree/fix/kunlun-paged-kv-layout) | [`7d63795`](https://github.com/QIW9/sglang-kunlun/commit/7d63795b7e41039c510d88f48eb5c388ee2f4fb2) | [`fix/kunlun-paged-kv-copy`](https://github.com/QIW9/sglang-kunlun/compare/fix/kunlun-paged-kv-layout...fix/kunlun-paged-kv-copy) |
| B10 · P1 | 扩展容量与签名 · Extend capacity and API | [中文](B10/issue.zh-CN.md) · [EN](B10/issue.en.md) | [中文](B10/pr.zh-CN.md) · [EN](B10/pr.en.md) | [main](https://github.com/QIW9/sglang-kunlun/tree/main) | [`8aeba8b`](https://github.com/QIW9/sglang-kunlun/commit/8aeba8bd9746d362a16e80180f867b8e7730f36d) | [`fix/kunlun-extend-page-capacity`](https://github.com/QIW9/sglang-kunlun/compare/main...fix/kunlun-extend-page-capacity) |
| B12 · P1 | 空闲页为零时追加 · In-page extends | [中文](B12/issue.zh-CN.md) · [EN](B12/issue.en.md) | [中文](B12/pr.zh-CN.md) · [EN](B12/pr.en.md) | [B10](https://github.com/QIW9/sglang-kunlun/tree/fix/kunlun-extend-page-capacity) | [`a62ed6f`](https://github.com/QIW9/sglang-kunlun/commit/a62ed6f9e20b87ea02fd879008b695bb730674e1) | [`fix/kunlun-in-page-extend`](https://github.com/QIW9/sglang-kunlun/compare/fix/kunlun-extend-page-capacity...fix/kunlun-in-page-extend) |
| B11 · P1 | 草稿前缀提交 · Partial KV commits | [中文](B11/issue.zh-CN.md) · [EN](B11/issue.en.md) | [中文](B11/pr.zh-CN.md) · [EN](B11/pr.en.md) | [B2](https://github.com/QIW9/sglang-kunlun/tree/fix/kunlun-paged-kv-layout) | [`c28efd9`](https://github.com/QIW9/sglang-kunlun/commit/c28efd9707f3e56a7988dc95a4a2d67062f53fd3) | [`fix/kunlun-partial-kv-commit`](https://github.com/QIW9/sglang-kunlun/compare/fix/kunlun-paged-kv-layout...fix/kunlun-partial-kv-commit) |
| B13 · P1 | 跨层共享 KV · Shared KV prefill | [中文](B13/issue.zh-CN.md) · [EN](B13/issue.en.md) | [中文](B13/pr.zh-CN.md) · [EN](B13/pr.en.md) | [B3](https://github.com/QIW9/sglang-kunlun/tree/fix/kunlun-prefill-causality) | [`c57860f`](https://github.com/QIW9/sglang-kunlun/commit/c57860f8c269e0ac640787774ab8c2248682e5b4) | [`fix/kunlun-shared-kv-prefill`](https://github.com/QIW9/sglang-kunlun/compare/fix/kunlun-prefill-causality...fix/kunlun-shared-kv-prefill) |
| B14 · P1 | 分组门控参数 · Grouped gate arguments | [中文](B14/issue.zh-CN.md) · [EN](B14/issue.en.md) | [中文](B14/pr.zh-CN.md) · [EN](B14/pr.en.md) | [main](https://github.com/QIW9/sglang-kunlun/tree/main) | [`2f4322f`](https://github.com/QIW9/sglang-kunlun/commit/2f4322f8f22d2c36f44462f96db873085a6eb852) | [`fix/kunlun-moe-gate-dispatch`](https://github.com/QIW9/sglang-kunlun/compare/main...fix/kunlun-moe-gate-dispatch) |
| B18 · P1 | 分组后端选择 · Grouped dispatch | [中文](B18/issue.zh-CN.md) · [EN](B18/issue.en.md) | [中文](B18/pr.zh-CN.md) · [EN](B18/pr.en.md) | [B15](https://github.com/QIW9/sglang-kunlun/tree/fix/kunlun-moe-route-weights) | [`0bdfbd6`](https://github.com/QIW9/sglang-kunlun/commit/0bdfbd696cd0c7671103ba1b084348ee5d142809) | [`fix/kunlun-grouped-router-backend`](https://github.com/QIW9/sglang-kunlun/compare/fix/kunlun-moe-route-weights...fix/kunlun-grouped-router-backend) |
| B19 · P1 | Kimi K2 门控 · Kimi K2 gate | [中文](B19/issue.zh-CN.md) · [EN](B19/issue.en.md) | [中文](B19/pr.zh-CN.md) · [EN](B19/pr.en.md) | [B17](https://github.com/QIW9/sglang-kunlun/tree/fix/kunlun-moe-topk-stubs) | [`c9fde22`](https://github.com/QIW9/sglang-kunlun/commit/c9fde2227c5d804ba3394060e0421a637d3164a6) | [`fix/kunlun-kimi-router`](https://github.com/QIW9/sglang-kunlun/compare/fix/kunlun-moe-topk-stubs...fix/kunlun-kimi-router) |
| B16 · P1 | 探针清理 · Probe cleanup | [中文](B16/issue.zh-CN.md) · [EN](B16/issue.en.md) | [中文](B16/pr.zh-CN.md) · [EN](B16/pr.en.md) | [main](https://github.com/QIW9/sglang-kunlun/tree/main) | [`fde402c`](https://github.com/QIW9/sglang-kunlun/commit/fde402c0c98e9e4c9f62347659866898adc31f6b) | [`fix/kunlun-health-probe-cleanup`](https://github.com/QIW9/sglang-kunlun/compare/main...fix/kunlun-health-probe-cleanup) |
| B21 · P1 | 草稿槽位回写 · Draft cache locations | [中文](B21/issue.zh-CN.md) · [EN](B21/issue.en.md) | [中文](B21/pr.zh-CN.md) · [EN](B21/pr.en.md) | [B15](https://github.com/QIW9/sglang-kunlun/tree/fix/kunlun-moe-route-weights) | [`681d4ce`](https://github.com/QIW9/sglang-kunlun/commit/681d4cebe70db7bae2e98a7d9d77b40e62c65e47) | [`fix/kunlun-draft-cache-locations`](https://github.com/QIW9/sglang-kunlun/compare/fix/kunlun-moe-route-weights...fix/kunlun-draft-cache-locations) |
| B22 · P1 | 过滤专家行 · Filtered SwiGLU | [中文](B22/issue.zh-CN.md) · [EN](B22/issue.en.md) | [中文](B22/pr.zh-CN.md) · [EN](B22/pr.en.md) | [B15](https://github.com/QIW9/sglang-kunlun/tree/fix/kunlun-moe-route-weights) | [`f483784`](https://github.com/QIW9/sglang-kunlun/commit/f483784ab175e40e397673edc07106c2641f8410) | [`fix/kunlun-moe-filtered-swiglu`](https://github.com/QIW9/sglang-kunlun/compare/fix/kunlun-moe-route-weights...fix/kunlun-moe-filtered-swiglu) |
| B23 · P1 | 门控 GELU 与平方 ReLU · Activation JIT | [中文](B23/issue.zh-CN.md) · [EN](B23/issue.en.md) | [中文](B23/pr.zh-CN.md) · [EN](B23/pr.en.md) | [B22](https://github.com/QIW9/sglang-kunlun/tree/fix/kunlun-moe-filtered-swiglu) | [`10c6a5b`](https://github.com/QIW9/sglang-kunlun/commit/10c6a5be2c6f336c9b7d8e087da1620fa530b2f3) | [`fix/kunlun-gelu-relu-activations`](https://github.com/QIW9/sglang-kunlun/compare/fix/kunlun-moe-filtered-swiglu...fix/kunlun-gelu-relu-activations) |
| B24 · P1 | 逐层缩放 · MHA score scale | [中文](B24/issue.zh-CN.md) · [EN](B24/issue.en.md) | [中文](B24/pr.zh-CN.md) · [EN](B24/pr.en.md) | [B20](https://github.com/QIW9/sglang-kunlun/tree/fix/kunlun-mixed-batch-metadata) | [`9129260`](https://github.com/QIW9/sglang-kunlun/commit/912926057334968e457f52c61aad50a130ed62af) | [`fix/kunlun-attention-scale`](https://github.com/QIW9/sglang-kunlun/compare/fix/kunlun-mixed-batch-metadata...fix/kunlun-attention-scale) |
| B25 · P1 | 激活兼容入口 · Activation exports | [中文](B25/issue.zh-CN.md) · [EN](B25/issue.en.md) | [中文](B25/pr.zh-CN.md) · [EN](B25/pr.en.md) | [B23](https://github.com/QIW9/sglang-kunlun/tree/fix/kunlun-gelu-relu-activations) | [`48e3645`](https://github.com/QIW9/sglang-kunlun/commit/48e36458a976ad3895748a6d138fce9fc1cb52ce) | [`fix/kunlun-sgl-kernel-activation-exports`](https://github.com/QIW9/sglang-kunlun/compare/fix/kunlun-gelu-relu-activations...fix/kunlun-sgl-kernel-activation-exports) |

## 可选优化 · Optional performance changes

| ID | 问题 · Finding | Issue | PR | 基线 · Base | 提交 · Commit | 分支差异 · Diff |
| --- | --- | --- | --- | --- | --- | --- |
| O7 · P2 | 探针完成后唤醒 · Probe wakeup | [中文](O7/issue.zh-CN.md) · [EN](O7/issue.en.md) | [中文](O7/pr.zh-CN.md) · [EN](O7/pr.en.md) | [B16](https://github.com/QIW9/sglang-kunlun/tree/fix/kunlun-health-probe-cleanup) | [`40ba2d6`](https://github.com/QIW9/sglang-kunlun/commit/40ba2d6bd8071851f01a62ebc1170444493029b5) | [`perf/kunlun-health-probe-wakeup`](https://github.com/QIW9/sglang-kunlun/compare/fix/kunlun-health-probe-cleanup...perf/kunlun-health-probe-wakeup) |
| O8 · P2 | Qwen3 融合 RoPE · Fused Qwen3 RoPE | [中文](O8/issue.zh-CN.md) · [EN](O8/issue.en.md) | [中文](O8/pr.zh-CN.md) · [EN](O8/pr.en.md) | [Core](https://github.com/QIW9/sglang-kunlun/tree/integration/p800-core) | [`04d616e`](https://github.com/QIW9/sglang-kunlun/commit/04d616ef6a40a75fc82925f6a5c2d742fb09954d) | [`perf/kunlun-qwen3-fused-rope`](https://github.com/QIW9/sglang-kunlun/compare/integration/p800-core...perf/kunlun-qwen3-fused-rope) |
| O9 · P2 | 复用预填充长度 · Prefill metadata | [中文](O9/issue.zh-CN.md) · [EN](O9/issue.en.md) | [中文](O9/pr.zh-CN.md) · [EN](O9/pr.en.md) | [B20](https://github.com/QIW9/sglang-kunlun/tree/fix/kunlun-mixed-batch-metadata) | [`c86d48c`](https://github.com/QIW9/sglang-kunlun/commit/c86d48c9b1e92f869e3fdc37dc0d5de3ca89d04e) | [`perf/kunlun-prefill-lengths`](https://github.com/QIW9/sglang-kunlun/compare/fix/kunlun-mixed-batch-metadata...perf/kunlun-prefill-lengths) |
| O10 · P2 | 调度签名缓存 · Launcher signature cache | [中文](O10/issue.zh-CN.md) · [EN](O10/issue.en.md) | [中文](O10/pr.zh-CN.md) · [EN](O10/pr.en.md) | [B15](https://github.com/QIW9/sglang-kunlun/tree/fix/kunlun-moe-route-weights) | [`9f318ac`](https://github.com/QIW9/sglang-kunlun/commit/9f318acb21a3cdd7ca9dc496a1c6735593abde0d) | [`perf/kunlun-kernel-launcher`](https://github.com/QIW9/sglang-kunlun/compare/fix/kunlun-moe-route-weights...perf/kunlun-kernel-launcher) |
| O11 · P2 | 分块前缀索引 · Prefix indices | [中文](O11/issue.zh-CN.md) · [EN](O11/issue.en.md) | [中文](O11/pr.zh-CN.md) · [EN](O11/pr.en.md) | [B15](https://github.com/QIW9/sglang-kunlun/tree/fix/kunlun-moe-route-weights) | [`9f6db6c`](https://github.com/QIW9/sglang-kunlun/commit/9f6db6c15e10c763665fd75d395f9792aa650079) | [`perf/kunlun-prefix-indices`](https://github.com/QIW9/sglang-kunlun/compare/fix/kunlun-moe-route-weights...perf/kunlun-prefix-indices) |
| O12 · P2 | 序列位置展开 · Sequence expansion | [中文](O12/issue.zh-CN.md) · [EN](O12/issue.en.md) | [中文](O12/pr.zh-CN.md) · [EN](O12/pr.en.md) | [B15](https://github.com/QIW9/sglang-kunlun/tree/fix/kunlun-moe-route-weights) | [`f1bd816`](https://github.com/QIW9/sglang-kunlun/commit/f1bd816f790efcd914094c13f81e9224a0b59e64) | [`perf/kunlun-sequence-expansion`](https://github.com/QIW9/sglang-kunlun/compare/fix/kunlun-moe-route-weights...perf/kunlun-sequence-expansion) |

## 复测与合入顺序 · Validation and merge order

- [`integration/p800-core`](https://github.com/QIW9/sglang-kunlun/commit/c63ca664e4bf7d3c26849a24874c94abe7724b86) 包含 B1、B2、B3、B6。B5 在此基线上修复混合精度，避免启动和掩码问题干扰验证。B7、B9、B11 依赖 B2，B12 依赖 B10，B13 依赖 B3。
- [`integration/p800-bugfixes`](https://github.com/QIW9/sglang-kunlun/commit/ee20933f47a95f500ab43bd4e9f3ff01c2015f4d) 汇合表中所有修复及测试。每个分支的 PR 描述列出其自身的测试数量。分支间有共用基线，测试数不可相加。
- The Core branch combines B1, B2, B3 and B6. Apply B5 on Core, B7/B9/B11 after B2, B12 after B10 and B13 after B3. The combined branch includes all fixes and their tests. Test counts overlap across branches.
- B17 依赖 B14，B19 依赖 B17，B18 依赖 B15，B20 依赖 B13。B21、B22 基于 B15，B23 基于 B22，B24 基于 B20，B25 基于 B23。O7、O8、O9 分别基于 B16、Core、B20，O10 至 O12 基于 B15。[含优化的集成分支](https://github.com/QIW9/sglang-kunlun/commit/60ca54611741652a3e85af7d96dcd4783b8119db) 包含所有修复和已列优化。
- Apply B17 after B14, B19 after B17, B18 after B15 and B20 after B13. B21 and B22 build on B15, B23 on B22, B24 on B20 and B25 on B23. O7, O8 and O9 build on B16, Core and B20 respectively. O10 through O12 build on B15. The optimization branch includes all fixes and the listed enhancements.

| 集成版本 · Integration | P800 通过 · Passed | CPU 通过 · Passed | CPU 跳过 · Skipped |
| --- | --- | --- | --- |
| [全部修复 · Fixes `ee20933`](https://github.com/QIW9/sglang-kunlun/commit/ee20933f47a95f500ab43bd4e9f3ff01c2015f4d) | 258 | 77 | 181 |
| [含优化 · With optimizations `60ca546`](https://github.com/QIW9/sglang-kunlun/commit/60ca54611741652a3e85af7d96dcd4783b8119db) | 324 | 113 | 211 |

CPU 环境使用 PyTorch 2.9.0，跳过的用例需要硬件或可选依赖。详细的服务对照、数值差异和验证范围见 [复测记录](validation.zh-CN.md)。

The CPU environment uses PyTorch 2.9.0. Skips require hardware or optional dependencies. See [validation notes](validation.en.md) for serving comparisons, numerical differences and coverage.

在已安装昆仑运行时的干净工作区中复测。以下命令假定 `origin` 指向此 fork。

Use a clean checkout with the Kunlun runtime and this fork as `origin`.

```bash
git fetch origin main integration/p800-bugfixes
git switch --detach origin/integration/p800-bugfixes
pre-commit run --from-ref origin/main --to-ref HEAD
python -m pytest -q test
```

## 审计范围 · Scope

H1 的 XCCL 选环回退仍能观察到，属于外部运行时行为。H3 的二维 RoPE 故障源于临时融合实验，复测基线没有启用该调用。H2、H4 和 O1–O8 是配置与性能对照，未计入故障数。O7 和 O8 为本次落地的原报告优化，O9 起为新优化。每项 PR 单独说明已覆盖及未覆盖的模型、算子和部署方式。

The XCCL ring fallback in H1 remains observable in the external runtime. H3 used an experimental fusion with a two-dimensional RoPE table that the baseline does not call. H2, H4 and O1–O8 are configuration and performance comparisons. O7 and O8 implement proposals from the report. New enhancements start at O9. The PR drafts distinguish operator coverage from full serving tests.
