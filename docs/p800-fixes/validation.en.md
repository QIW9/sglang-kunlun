<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# Two-device P800 validation

[Branch and draft index](README.md) · [中文](validation.zh-CN.md)

## Counting and comparison

The serving matrix ran on [`6c4d0d5`](https://github.com/QIW9/sglang-kunlun/commit/6c4d0d5a0496938f56799a8d8b1d9f6cfed51d39) (B1–B20) with two P800 OAM devices, SGLang 0.5.14 and PyTorch 2.9.0+cu128 via torch_xmlir. Compare complete greedy token ID sequences including EOS. Ordinary generation, stress tests and operator tests use different samples. Do not add the rows. Follow-up checks identify their revisions and apply only to the stated configurations.

| Check | Result | Control |
| --- | --- | --- |
| Startup and serving | 31/31 | All workers ready, client tasks complete and server process alive before requested shutdown |
| Regular inference | 1008/1012 | 23 configurations with 22 inputs each, run separately and concurrently against Transformers on FP32 CPU |
| Small-pool allocation | 288/288 | Six small/large pool pairs plus eager and overlap, 36 outputs each |
| Additional stress | 222/222 | Identical requests with small and large pools |
| Graph vs eager | 272/272 | Compare each output at a fixed generation length |
| Dynamic batches | 510/510 | Vary batch and capture sizes and check against reference sequences |
| Cache turnover | 380/380 each | Separate small-pool and Radix workloads |
| Natural stop and streaming | 57/57 and 8/8 | Batched 1,536-token prompts plus ordinary and streamed outputs for four prompts, including cumulative prefixes and completion markers |

Both tokenizer workers served six endpoints each. During draining `/ready` returned 507 and liveness returned 200. Readiness recovered to 200. XCCL continued to report device-index and ring-selection fallback warnings. Some runs logged a watchdog event or required forced cleanup after termination was requested. The alive check precedes termination. Graceful shutdown across all configurations remains unverified.

## Numerical differences and follow-up checks

- **Qwen2.5-0.5B-Instruct**. The 256- and 8192-token chunk configurations agree on 44/44 outputs. Each differs from CPU for the same `Once upon a time` prompt in sequential and concurrent runs. Given the same first nine generated tokens, CPU FP32 candidates 12163 and 572 differ by 0.00580. Three P800 runs report a tie and select 572. The CPU reference uses `repetition_penalty=1.0`. Qwen3-0.6B and Qwen3-4B showed no differences in the regular cases above.
- **Mixed scheduling**. On [`7f3aeb4`](https://github.com/QIW9/sglang-kunlun/commit/7f3aeb440694b6a19b9803868722570457374c98) with Radix disabled and 256-token chunks, only 3/21 mixed outputs agreed with the control. After [B20](B20/pr.en.md) all 21 match. With Radix and the default chunk budget a separate run matched 21/21. Split prefill was checked at operator level only.
- **Radix with 256-token chunks**. With mixed scheduling fixed, [`6c4d0d5`](https://github.com/QIW9/sglang-kunlun/commit/6c4d0d5a0496938f56799a8d8b1d9f6cfed51d39) and [`6848c70`](https://github.com/QIW9/sglang-kunlun/commit/6848c70cf15b2ac3878238e081e29ca4b617c80f) agree on 21/21 in each of two comparisons. Toggling mixed scheduling changed one 72-token continuation at token 46. Given the same prefix, CPU FP32 candidates 308 and 279 differed by 0.00667 and tied in FP16. Requesting output probabilities in additional runs yielded 308 on both device configurations. That check did not reproduce the disagreement. Rounding alone has not been established as the cause of all differences.
- **Random Qwen3MoE**. On [`f9582d2`](https://github.com/QIW9/sglang-kunlun/commit/f9582d2cf43fb350fce956c6a00e9f299d0a264f) the two-layer FP16 model uses eight experts and top-2 routing. Three TP2 configurations (eager, graphs and chunking) agree on all 24 outputs, each matching 18/24 FP32 CPU results. TP1 matches CPU on 20/24 and TP2 on 22/24. This experiment verifies warmup and generation. Large pretrained MoE and multi-node expert parallelism remain untested.

## Interpreting the performance data

[O7](O7/pr.en.md) measures local idle-service probe latency. [O9](O9/pr.en.md) measures prefill metadata preparation. Both issue drafts include reproduction scripts. Configuration comparisons and microbenchmarks do not establish end-to-end generation throughput. Only necessary settings and aggregate observations are published. The drafts omit raw server logs, model weights and local paths.

## Follow-up validation for B24, B25 and the optimization branch

The 31-run serving matrix above applies to B20. The following follow-up checks use separate inputs and revisions.

- [`3053e71`](https://github.com/QIW9/sglang-kunlun/commit/3053e71fbc10ea2ec5e557394638510036fa9c7a) includes B1 through B24. For Qwen3-0.6B with two devices, FP16, 256-token chunks, Radix and overlap off, mixed scheduling off and on each matched 44/44 regular CPU references. Another mixed-batch comparison agreed on 21/21 outputs. The tiny random Qwen3MoE matched its earlier two-device graph control on 24/24 outputs.
- [`ee20933`](https://github.com/QIW9/sglang-kunlun/commit/ee20933f47a95f500ab43bd4e9f3ff01c2015f4d) adds [B25](B25/pr.en.md). A fresh process loaded the plugin and served the tiny random Qwen3MoE. All 24 outputs matched the same-device B24 control. The P800 host passed 258 tests. CPU passed 77 and skipped 181.
- [`60ca546`](https://github.com/QIW9/sglang-kunlun/commit/60ca54611741652a3e85af7d96dcd4783b8119db) includes O7 through O12. The P800 host passed 324 tests. CPU passed 113 and skipped 211. CPU skips require hardware or optional runtime dependencies.

### Scope of the optional performance measurements

[O8](O8/pr.en.md) defaults to off on the optimization integration above. With fusion off and on, two-device Qwen3-0.6B matched 44/44 CPU references per setting. At batch eight with 128 input and 32 output tokens, median request latency fell from 171.28 ms to 158.28 ms. All 72 timed sequences matched after two warmups and nine timed batches per setting. Both devices logged table preparation. The services remained alive until requested termination. Cleanup included forced exits, so graceful shutdown remains unverified.

[O10](O10/issue.en.md) measures Python dispatch. [O11](O11/pr.en.md) and [O12](O12/pr.en.md) compare each topic against B15. At width 256, single-row prefix indexing rose from 58.92 µs to 63.18 µs and 128 rows fell from 6945.56 µs to 148.14 µs. At the same 128-row shape, sequence expansion fell from 289.24 µs to 108.47 µs.
