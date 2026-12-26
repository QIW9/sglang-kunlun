<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# P800 修复与复测 · P800 fixes and validation

[全部修复 · All fixes](https://github.com/QIW9/sglang-kunlun/tree/integration/p800-bugfixes) · [核心修复 · Core](https://github.com/QIW9/sglang-kunlun/tree/integration/p800-core) · [完整代码变更 · Combined diff](https://github.com/QIW9/sglang-kunlun/compare/6b45561853e4d140640b159d0393c95716668d1e...3a16380fddad5adcfcbbdf2619b9998dac73c3c3)

复测基线为 [`6b45561`](https://github.com/QIW9/sglang-kunlun/commit/6b45561853e4d140640b159d0393c95716668d1e)，审计版本为 [`9244e1a`](https://github.com/QIW9/sglang-kunlun/commit/9244e1aa2095765f715dd6e762f8926943249657)。两者之间只有文档变动。B1 至 B6 沿用原报告的编号，其余编号用于本次复测。优先处理影响输出正确性或服务可用性的内核路径。P0 表示启动失败、服务退出或已观测到静默数据错误，P1 表示特定配置或接口受影响。

The retest baseline differs from the audited version only in documentation. B1–B6 retain the audit IDs. Later IDs are local to this review. P0 covers startup failures, serving exits and observed silent errors. P1 covers failures limited to specific settings or APIs.

每行提供两种语言各一份 Issue 和 PR 描述。标题取文件的一级标题。填写 [Bug Report 表单](../../.github/ISSUE_TEMPLATE/002_bug_report.yaml) 时将四节内容分别粘贴到对应字段。[PR 模板](../../.github/PULL_REQUEST_TEMPLATE.md) 中的 `FIX #xxxx` 以注释保留，正式提交时换成目标仓库分配的编号。B2 和 B8 另列已有上游讨论，提交前需核对范围。此处提供描述和分支，未向上游发帖。

Each row links separate Chinese and English issue and PR drafts. Use the first heading as the title, then copy the four issue fields or the PR body. Replace the commented `FIX #xxxx` with a real target issue when assigned. Check the existing upstream discussions linked from B2 and B8 before filing. No upstream submissions were made.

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
| B8 · P1 | DeepSeek V4 字节数 · Token and page bytes | [中文](B8/issue.zh-CN.md) · [EN](B8/issue.en.md) | [中文](B8/pr.zh-CN.md) · [EN](B8/pr.en.md) | [main](https://github.com/QIW9/sglang-kunlun/tree/main) | [`56943bc`](https://github.com/QIW9/sglang-kunlun/commit/56943bcb3e1d15ebf66b20dc7aa83e22979b700d) | [`fix/kunlun-dsv4-kv-byte-counts`](https://github.com/QIW9/sglang-kunlun/compare/main...fix/kunlun-dsv4-kv-byte-counts) |
| B9 · P1 | 跨页移动 · KV copy | [中文](B9/issue.zh-CN.md) · [EN](B9/issue.en.md) | [中文](B9/pr.zh-CN.md) · [EN](B9/pr.en.md) | [B2](https://github.com/QIW9/sglang-kunlun/tree/fix/kunlun-paged-kv-layout) | [`7d63795`](https://github.com/QIW9/sglang-kunlun/commit/7d63795b7e41039c510d88f48eb5c388ee2f4fb2) | [`fix/kunlun-paged-kv-copy`](https://github.com/QIW9/sglang-kunlun/compare/fix/kunlun-paged-kv-layout...fix/kunlun-paged-kv-copy) |
| B10 · P1 | 扩展容量与签名 · Extend capacity and API | [中文](B10/issue.zh-CN.md) · [EN](B10/issue.en.md) | [中文](B10/pr.zh-CN.md) · [EN](B10/pr.en.md) | [main](https://github.com/QIW9/sglang-kunlun/tree/main) | [`8aeba8b`](https://github.com/QIW9/sglang-kunlun/commit/8aeba8bd9746d362a16e80180f867b8e7730f36d) | [`fix/kunlun-extend-page-capacity`](https://github.com/QIW9/sglang-kunlun/compare/main...fix/kunlun-extend-page-capacity) |
| B12 · P1 | 空闲页为零时追加 · In-page extends | [中文](B12/issue.zh-CN.md) · [EN](B12/issue.en.md) | [中文](B12/pr.zh-CN.md) · [EN](B12/pr.en.md) | [B10](https://github.com/QIW9/sglang-kunlun/tree/fix/kunlun-extend-page-capacity) | [`a62ed6f`](https://github.com/QIW9/sglang-kunlun/commit/a62ed6f9e20b87ea02fd879008b695bb730674e1) | [`fix/kunlun-in-page-extend`](https://github.com/QIW9/sglang-kunlun/compare/fix/kunlun-extend-page-capacity...fix/kunlun-in-page-extend) |
| B11 · P1 | 草稿前缀提交 · Partial KV commits | [中文](B11/issue.zh-CN.md) · [EN](B11/issue.en.md) | [中文](B11/pr.zh-CN.md) · [EN](B11/pr.en.md) | [B2](https://github.com/QIW9/sglang-kunlun/tree/fix/kunlun-paged-kv-layout) | [`c28efd9`](https://github.com/QIW9/sglang-kunlun/commit/c28efd9707f3e56a7988dc95a4a2d67062f53fd3) | [`fix/kunlun-partial-kv-commit`](https://github.com/QIW9/sglang-kunlun/compare/fix/kunlun-paged-kv-layout...fix/kunlun-partial-kv-commit) |
| B13 · P1 | 跨层共享 KV · Shared KV prefill | [中文](B13/issue.zh-CN.md) · [EN](B13/issue.en.md) | [中文](B13/pr.zh-CN.md) · [EN](B13/pr.en.md) | [B3](https://github.com/QIW9/sglang-kunlun/tree/fix/kunlun-prefill-causality) | [`c57860f`](https://github.com/QIW9/sglang-kunlun/commit/c57860f8c269e0ac640787774ab8c2248682e5b4) | [`fix/kunlun-shared-kv-prefill`](https://github.com/QIW9/sglang-kunlun/compare/fix/kunlun-prefill-causality...fix/kunlun-shared-kv-prefill) |

## 复测与合入顺序 · Validation and merge order

- [`integration/p800-core`](https://github.com/QIW9/sglang-kunlun/commit/c63ca664e4bf7d3c26849a24874c94abe7724b86) 包含 B1、B2、B3、B6。B5 在此基线上修复混合精度，避免启动和掩码问题干扰验证。B7、B9、B11 依赖 B2，B12 依赖 B10，B13 依赖 B3。
- [`integration/p800-bugfixes`](https://github.com/QIW9/sglang-kunlun/commit/3a16380fddad5adcfcbbdf2619b9998dac73c3c3) 汇合表中所有修复及测试。每个分支的 PR 描述列出其自身的测试数量。分支间有共用基线，测试数不可相加。
- The Core branch combines B1, B2, B3 and B6. Apply B5 on Core, B7/B9/B11 after B2, B12 after B10 and B13 after B3. The combined branch includes all fixes and their tests. Test counts overlap across branches.
- 双卡 P800 环境的合并测试为 105 项通过。独立 PyTorch CPU 环境通过 56 项，另有 49 项因设备或可选依赖要求跳过。Qwen2.5 的 256 与 8192 分块配置输出完全一致，均有 2/44 条与 FP32 CPU 参考不同，均来自同一短续写。
- On the P800 host, 105 tests passed on the combined checkout. A separate CPU environment passed 56 and skipped 49 for device or dependency requirements. The Qwen2.5 runs at chunk sizes 256 and 8192 agree on all 44 outputs. Both differ from the FP32 CPU reference on two runs of the same short continuation.

在已安装昆仑运行时的干净工作区中复测。以下命令假定 `origin` 指向此 fork。

Use a clean checkout with the Kunlun runtime and this fork as `origin`.

```bash
git fetch origin main integration/p800-bugfixes
git switch --detach origin/integration/p800-bugfixes
pre-commit run --from-ref origin/main --to-ref HEAD
python -m pytest -q test
```

## 审计范围 · Scope

H1 的 XCCL 选环回退仍能观察到，属于外部运行时行为。H3 的二维 RoPE 故障源于临时融合实验，复测基线没有启用该调用。H2、H4 和 O1–O8 提供配置与性能对照，不作为已确认的生产代码故障计数。每项 PR 单独说明已覆盖及未覆盖的模型、算子和部署方式。

The XCCL ring fallback in H1 remains observable in the external runtime. H3 used an experimental fusion with a two-dimensional RoPE table that the baseline does not call. H2, H4 and O1–O8 are configuration and performance comparisons. The PR drafts distinguish operator coverage from full serving tests.
