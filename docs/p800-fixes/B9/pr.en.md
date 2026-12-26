<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# [Bugfix][Kernel][Attention][Speculative] Move per-layer KV slots using page and offset indices

## PR Description

[Related issue description and reproduction](https://github.com/QIW9/sglang-kunlun/blob/docs/p800-bugfixes/docs/p800-fixes/B9/issue.en.md) · [`7d63795`](https://github.com/QIW9/sglang-kunlun/commit/7d63795b7e41039c510d88f48eb5c388ee2f4fb2) · [`fix/kunlun-paged-kv-layout...fix/kunlun-paged-kv-copy`](https://github.com/QIW9/sglang-kunlun/compare/fix/kunlun-paged-kv-layout...fix/kunlun-paged-kv-copy)

The diff starts at [`fix/kunlun-paged-kv-layout`](https://github.com/QIW9/sglang-kunlun/tree/48eea544d7a12d82e0cea78066994c4c489b9974). When submitting individually, land its prerequisites first.

<!-- FIX #xxxx -->
<!-- Replace the placeholder with the assigned issue number and remove the comment delimiters when submitting. -->

### Problem and impact

With `enable_kv_cache_copy=True`, constructing a Kunlun MHA pool raises `RuntimeError: 0 compatible backends for target (cuda)`. Both 64- and 128-wide values reproduce it. Callers that depend on cache movement cannot reach the copy step.

Pages are ordered by head. The data for all heads of one logical token does not form a contiguous memory row.

### Implementation

Override the parent copy initialization to avoid the unsupported Triton warm-up. Reuse slot mapping and the asynchronous bounds checks. Gather source rows before writing targets for each layer’s K and V buffers. Handle empty inputs and mismatched source and target counts explicitly.

- [`sglang_kunlun/hooks/mem_cache/kunlun_pools.py`](https://github.com/QIW9/sglang-kunlun/blob/7d63795b7e41039c510d88f48eb5c388ee2f4fb2/sglang_kunlun/hooks/mem_cache/kunlun_pools.py)
- [`test/test_kunlun_paged_kv.py`](https://github.com/QIW9/sglang-kunlun/blob/7d63795b7e41039c510d88f48eb5c388ee2f4fb2/test/test_kunlun_paged_kv.py)

### Test environment and commands

TencentOS Server 3.2, two P800 OAM devices, driver 5.0.21.43. Python 3.10.22, SGLang 0.5.14, PyTorch 2.9.0+cu128 via torch_xmlir, kunlun_ops 0.1.204, xspeedgate_ops 1.4.0 and XCCL 3.1.8.1.

These commands assume a clean checkout with this fork as `origin` and a configured Kunlun runtime and plugin.

```bash
git fetch origin fix/kunlun-paged-kv-layout fix/kunlun-paged-kv-copy
git switch --detach origin/fix/kunlun-paged-kv-copy
pre-commit run --from-ref origin/fix/kunlun-paged-kv-layout --to-ref HEAD
pytest -q test/test_kunlun_paged_kv.py
pytest -q test
```

### Validation results

On the P800 host, `pytest -q test` passed all 14 tests on this branch. In a separate PyTorch 2.9.0 CPU environment, 6 passed and 8 skipped for device or optional dependency requirements.

- CPU checks cover an overlapping reversal, empty input and unequal slot counts.
- Two P800 cases exercise two layers, four heads, widths 128/64 and 128/128, mixed index dtypes, overlap across pages and repeated sources. They verify every target and check the reserved page and unrelated locations.

### Compatibility and limits

Based on `fix/kunlun-paged-kv-layout`. Temporary rows are gathered for one buffer at a time. Coverage is limited to construction and movement. Full EAGLE serving, ordering for duplicate destinations and graph capture performance were not measured.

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
- `[Speculative]` – Speculative-decoding paths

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
