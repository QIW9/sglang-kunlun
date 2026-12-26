<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# [Bugfix][Kernel][Attention] Honor layer causality for raw and paged prefill

## PR Description

[Related issue description and reproduction](https://github.com/QIW9/sglang-kunlun/blob/docs/p800-bugfixes/docs/p800-fixes/B3/issue.en.md) · [`17781e1`](https://github.com/QIW9/sglang-kunlun/commit/17781e120407bd6f169657652243475038477718) · [`main...fix/kunlun-prefill-causality`](https://github.com/QIW9/sglang-kunlun/compare/main...fix/kunlun-prefill-causality)

<!-- FIX #xxxx -->
<!-- Replace the placeholder with the assigned issue number and remove the comment delimiters when submitting. -->

### Problem and impact

Requests return HTTP 200 but identical inputs can change with chunking and batch composition. A 512-token Qwen3-0.6B example should produce `[59604, 151645]`. With 256-token chunks, the serial run adds a period and a concurrent run returns only `[151645]`. With Radix enabled, only 30 of 44 outputs match across 22 prompts run serially and concurrently.

Compare full token ID sequences including EOS. Concurrency can change which rows fail. The operator test below makes the assertion independent of scheduling.

### Implementation

Pass the existing `causal` flag to both `prefill_attention` calls. Preserve page tables, length metadata and window settings. Test token visibility with uniform attention scores and a single nonzero last value. Commit `2ca3733` isolates pre-existing formatting and unused-local cleanup from the following functional commit.

- [`sglang_kunlun/hooks/layers/attention/kunlun_backend.py`](https://github.com/QIW9/sglang-kunlun/blob/17781e120407bd6f169657652243475038477718/sglang_kunlun/hooks/layers/attention/kunlun_backend.py)
- [`test/test_kunlun_prefill_causality.py`](https://github.com/QIW9/sglang-kunlun/blob/17781e120407bd6f169657652243475038477718/test/test_kunlun_prefill_causality.py)

### Test environment and commands

TencentOS Server 3.2, two P800 OAM devices, driver 5.0.21.43. Python 3.10.22, SGLang 0.5.14, PyTorch 2.9.0+cu128 via torch_xmlir, kunlun_ops 0.1.204, xspeedgate_ops 1.4.0 and XCCL 3.1.8.1.

These commands assume a clean checkout with this fork as `origin` and a configured Kunlun runtime and plugin.

```bash
git fetch origin main fix/kunlun-prefill-causality
git switch --detach origin/fix/kunlun-prefill-causality
pre-commit run --from-ref origin/main --to-ref HEAD
pytest -q test/test_kunlun_prefill_causality.py
pytest -q test
```

### Validation results

On the P800 host, `pytest -q test` passed all 11 tests on this branch. In a separate PyTorch 2.9.0 CPU environment, 1 passed and 10 skipped for device or optional dependency requirements.

- The operator suite went from three failures and three passes to six passes across decoder, encoder and cross attention with zero or 128 prefix tokens.
- Service runs also used B2. Qwen3-0.6B improved from 35/44 to 44/44 at chunk size 256, 30/44 to 44/44 with Radix and 45/57 to 57/57 in long batches with natural stopping. Four plain HTTP and four streamed single requests matched the reference.
- Qwen3-4B improved from 41/44 to 44/44. Qwen2.5-0.5B-Instruct improved from 40/44 to 42/44 against CPU and matched all 44 device outputs at chunk size 8,192.

### Compatibility and limits

The Qwen2.5 continuation of `Once upon a time` also differs from FP32 CPU in the serial and concurrent device control. Encoder and cross attention were exercised at the operator level. MLA and speculative attention calls are unchanged.

---

## Checklist (Required)

- [x] All code changes pass the [`pre-commit`](https://github.com/baidu-baige/sglang-kunlun/blob/main/CONTRIBUTING.md) checks.
- [x] Commits are signed off using `git commit -s`.
- [x] The PR title is properly classified (see below).

---

## PR Type

- `[Bugfix]` – Bug fixes
- `[Kernel]` – Kernel shims and operator implementations
- `[Attention]` – Attention backends and KV-cache access

---

<details>
<summary><b>Detailed Checklist (Click to Expand)</b></summary>

<p>Thank you for contributing to <b>SGLang Kunlun</b>!
To help us maintain high code quality and streamline the review process, please ensure your PR meets the following requirements.</p>

<h3>1. Code Quality</h3>

<ul>
    <li>All linting and formatting checks pass (<code>pre-commit</code>).</li>
    <li>The code is well-structured and sufficiently documented.</li>
    <li>The change is designed with maintainability and readability in mind.</li>
</ul>

<h3>2. Testing</h3>

<ul>
    <li>Relevant unit tests are added or updated.</li>
    <li>Integration tests are included when applicable.</li>
    <li>Existing tests continue to pass.</li>
</ul>

<h3>3. DCO Compliance</h3>

<p>This project follows the
<a href="https://github.com/baidu-baige/sglang-kunlun/blob/main/DCO">Developer Certificate of Origin (DCO)</a>.</p>

<ul>
    <li>All commits include a <code>Signed-off-by:</code> line.</li>
    <li>Use <code>git commit -s</code> to automatically add the sign-off.</li>
</ul>

<h3>4. Review Expectations</h3>

<p>During the review process, maintainers may take the following steps.</p>

<ul>
    <li>Request code refactoring or additional tests.</li>
    <li>Ask for clarifications on design decisions.</li>
    <li>Suggest performance, stability, or maintainability improvements.</li>
</ul>

<p>We appreciate your patience and collaboration throughout the review process!</p>

</details>
