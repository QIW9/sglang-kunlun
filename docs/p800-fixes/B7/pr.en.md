<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# [Bugfix][Kernel][Attention] Pad paged values to the physical KV head width

## PR Description

[Related issue description and reproduction](https://github.com/QIW9/sglang-kunlun/blob/docs/p800-bugfixes/docs/p800-fixes/B7/issue.en.md) · [`0f3b2a8`](https://github.com/QIW9/sglang-kunlun/commit/0f3b2a8656ab332355f7a6eb5281f44721a447cb) · [`fix/kunlun-paged-kv-layout...fix/kunlun-kv-value-padding`](https://github.com/QIW9/sglang-kunlun/compare/fix/kunlun-paged-kv-layout...fix/kunlun-kv-value-padding)

The diff starts at [`fix/kunlun-paged-kv-layout`](https://github.com/QIW9/sglang-kunlun/tree/48eea544d7a12d82e0cea78066994c4c489b9974). When submitting individually, land its prerequisites first.

<!-- FIX #xxxx -->
<!-- Replace the placeholder with the assigned issue number and remove the comment delimiters when submitting. -->

### Problem and impact

Writing seven slots across pages of a four-head FP16 cache returns successfully. Keys read back exactly, while the live part of the values differs from the input. Startup and shape checks alone miss this silent error.

Compare the contents of each head. Tensor shapes and a successful kernel return alone cannot detect this error.

### Implementation

Subtract the actual V width from the physical head width and pad only the missing elements. Check ranks, K width, V bounds, slot count and head count for both token-first and head-first inputs. Keep the four-dimensional layout and existing writer from B2.

- [`sglang_kunlun/hooks/mem_cache/kunlun_pools.py`](https://github.com/QIW9/sglang-kunlun/blob/0f3b2a8656ab332355f7a6eb5281f44721a447cb/sglang_kunlun/hooks/mem_cache/kunlun_pools.py)
- [`test/test_kunlun_value_padding.py`](https://github.com/QIW9/sglang-kunlun/blob/0f3b2a8656ab332355f7a6eb5281f44721a447cb/test/test_kunlun_value_padding.py)

### Test environment and commands

TencentOS Server 3.2, two P800 OAM devices, driver 5.0.21.43. Python 3.10.22, SGLang 0.5.14, PyTorch 2.9.0+cu128 via torch_xmlir, kunlun_ops 0.1.204, xspeedgate_ops 1.4.0 and XCCL 3.1.8.1.

These commands assume a clean checkout with this fork as `origin` and a configured Kunlun runtime and plugin.

```bash
git fetch origin fix/kunlun-paged-kv-layout fix/kunlun-kv-value-padding
git switch --detach origin/fix/kunlun-kv-value-padding
pre-commit run --from-ref origin/fix/kunlun-paged-kv-layout --to-ref HEAD
pytest -q test/test_kunlun_value_padding.py
pytest -q test
```

### Validation results

On the P800 host, `pytest -q test` passed all 31 tests on this branch. In a separate PyTorch 2.9.0 CPU environment, 22 passed and 9 skipped for device or optional dependency requirements.

- The 17 CPU cases went from 11 failures and six passes to all passing. They exercise pre-padded input, different declared widths, invalid heads, oversized values and mismatched row counts.
- P800 round trips for 128/96, 128/64 and 192/128 all preserved the live data for every head and filled the entire tail with zeros across page boundaries.

### Compatibility and limits

Based on `fix/kunlun-paged-kv-layout`. The evidence covers MHA writes and readback. It does not establish end-to-end quality for every asymmetric model or behavior of quantized caches.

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
