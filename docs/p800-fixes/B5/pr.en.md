<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# [Bugfix][Kernel][Attention] Align FP16 and BF16 cache writes and attention inputs

## PR Description

[Related issue description and reproduction](https://github.com/QIW9/sglang-kunlun/blob/docs/p800-bugfixes/docs/p800-fixes/B5/issue.en.md) · [`a82448c`](https://github.com/QIW9/sglang-kunlun/commit/a82448c2ef1fecc5d753829a37ad5d54e91d7c96) · [`integration/p800-core...fix/kunlun-mixed-kv-dtype`](https://github.com/QIW9/sglang-kunlun/compare/integration/p800-core...fix/kunlun-mixed-kv-dtype)

The diff starts at [`integration/p800-core`](https://github.com/QIW9/sglang-kunlun/tree/c63ca664e4bf7d3c26849a24874c94abe7724b86). When submitting individually, land its prerequisites first.

<!-- FIX #xxxx -->
<!-- Replace the placeholder with the assigned issue number and remove the comment delimiters when submitting. -->

### Problem and impact

With an FP16 model and BF16 KV, both ranks allocate bfloat16 caches before the writer reads a missing `enable_int8_kv_cache` attribute. Bypassing only that lookup gets through graph capture, but warm-up then fails with `prefill_attention unimplemented`. Reversing the precision pair also fails in operator tests.

Check the KV write during graph capture and raw prefill during warm-up separately. The earlier failure can hide the second one.

### Implementation

Convert half-precision writes to the requested storage type without scaling inputs in place. Match raw K/V to Q and use the stored tensors for paged reads. Restore the model output dtype after a half-precision conversion in ordinary prefill and decode. Retain the explicit INT8 switch and report unsupported conversions with their dtypes.

- [`sglang_kunlun/hooks/layers/attention/kunlun_backend.py`](https://github.com/QIW9/sglang-kunlun/blob/a82448c2ef1fecc5d753829a37ad5d54e91d7c96/sglang_kunlun/hooks/layers/attention/kunlun_backend.py)
- [`sglang_kunlun/hooks/mem_cache/kunlun_pools.py`](https://github.com/QIW9/sglang-kunlun/blob/a82448c2ef1fecc5d753829a37ad5d54e91d7c96/sglang_kunlun/hooks/mem_cache/kunlun_pools.py)
- [`test/test_kunlun_mixed_kv_dtype.py`](https://github.com/QIW9/sglang-kunlun/blob/a82448c2ef1fecc5d753829a37ad5d54e91d7c96/test/test_kunlun_mixed_kv_dtype.py)

### Test environment and commands

TencentOS Server 3.2, two P800 OAM devices, driver 5.0.21.43. Python 3.10.22, SGLang 0.5.14, PyTorch 2.9.0+cu128 via torch_xmlir, kunlun_ops 0.1.204, xspeedgate_ops 1.4.0 and XCCL 3.1.8.1.

These commands assume a clean checkout with this fork as `origin` and a configured Kunlun runtime and plugin.

```bash
git fetch origin integration/p800-core fix/kunlun-mixed-kv-dtype
git switch --detach origin/fix/kunlun-mixed-kv-dtype
pre-commit run --from-ref origin/integration/p800-core --to-ref HEAD
pytest -q test/test_kunlun_mixed_kv_dtype.py
pytest -q test
```

### Validation results

On the P800 host, `pytest -q test` passed all 43 tests on this branch. In a separate PyTorch 2.9.0 CPU environment, 14 passed and 29 skipped for device or optional dependency requirements.

- The four dtype combinations across writes, raw prefill, paged prefill and decode previously produced eight passes and eight failures. All 16 now pass. Additional checks cover unsupported storage and input preservation.
- Qwen3-0.6B TP2 matched on 44/44 requests in each of six runs covering both mixed directions, both with 256-token chunks, and the FP16 and BF16 controls, 264 total. Repeated the original case and the reverse chunked case after the last adjustment, 44/44 each.

### Compatibility and limits

Based on `integration/p800-core` to isolate the precision changes. Quantized models, MLA and end-to-end speculative decoding were not tested. No new INT8 or FP8 combinations are claimed.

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
