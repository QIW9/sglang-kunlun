<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# [Bugfix][Kernel][Attention][Speculative] Commit only accepted draft prefixes to paged KV

## PR Description

[Related issue description and reproduction](https://github.com/QIW9/sglang-kunlun/blob/docs/p800-bugfixes/docs/p800-fixes/B11/issue.en.md) · [`c28efd9`](https://github.com/QIW9/sglang-kunlun/commit/c28efd9707f3e56a7988dc95a4a2d67062f53fd3) · [`fix/kunlun-paged-kv-layout...fix/kunlun-partial-kv-commit`](https://github.com/QIW9/sglang-kunlun/compare/fix/kunlun-paged-kv-layout...fix/kunlun-partial-kv-commit)

The diff starts at [`fix/kunlun-paged-kv-layout`](https://github.com/QIW9/sglang-kunlun/tree/48eea544d7a12d82e0cea78066994c4c489b9974). When submitting individually, land its prerequisites first.

<!-- FIX #xxxx -->
<!-- Replace the placeholder with the assigned issue number and remove the comment delimiters when submitting. -->

### Problem and impact

Each of two requests has three candidate slots. Only one row of the first and two rows of the second should be committed. `set_kv_buffer_prefix_valid` enters the parent’s contiguous-row writer and P800 raises `0 compatible backends for target (cuda)`. Ordinary full-batch writes miss this API.

Uncommitted rows can still point to existing cache entries. The test fills all slots with a sentinel and checks untouched regions.

### Implementation

Check the slot matrix, per-request length vector and dense K/V row counts. Compare each column offset to its row length, then select matching slots and K/V rows with the same indices. Reuse the paged writer, passing through layer overrides and scales. Return early for empty batches and all-zero commits.

- [`sglang_kunlun/hooks/mem_cache/kunlun_pools.py`](https://github.com/QIW9/sglang-kunlun/blob/c28efd9707f3e56a7988dc95a4a2d67062f53fd3/sglang_kunlun/hooks/mem_cache/kunlun_pools.py)
- [`test/test_kunlun_partial_kv_commit.py`](https://github.com/QIW9/sglang-kunlun/blob/c28efd9707f3e56a7988dc95a4a2d67062f53fd3/test/test_kunlun_partial_kv_commit.py)

### Test environment and commands

TencentOS Server 3.2, two P800 OAM devices, driver 5.0.21.43. Python 3.10.22, SGLang 0.5.14, PyTorch 2.9.0+cu128 via torch_xmlir, kunlun_ops 0.1.204, xspeedgate_ops 1.4.0 and XCCL 3.1.8.1.

These commands assume a clean checkout with this fork as `origin` and a configured Kunlun runtime and plugin.

```bash
git fetch origin fix/kunlun-paged-kv-layout fix/kunlun-partial-kv-commit
git switch --detach origin/fix/kunlun-partial-kv-commit
pre-commit run --from-ref origin/fix/kunlun-paged-kv-layout --to-ref HEAD
pytest -q test/test_kunlun_partial_kv_commit.py
pytest -q test
```

### Validation results

On the P800 host, `pytest -q test` passed all 18 tests on this branch. In a separate PyTorch 2.9.0 CPU environment, 5 passed and 13 skipped for device or optional dependency requirements.

- The seven added cases went from six failures and one pass to all passing. They cover partial, full and zero acceptance, CPU and device indices, empty batches and mismatched shapes.
- Comparing both entire layers verifies cross-page writes, untouched suffixes and `layer_id_override` while ensuring the unrelated layer stays intact.

### Compatibility and limits

Based on `fix/kunlun-paged-kv-layout`. Compacting indices with `nonzero` may synchronize the device. The tests cover the API contract. Full DFlash model execution, graph capture and throughput were not evaluated.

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
