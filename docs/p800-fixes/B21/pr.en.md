<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# [Bugfix][Kernel][Speculative] Write contiguous draft cache locations back to INT64 buffers

## PR Description

[Related issue description and reproduction](https://github.com/QIW9/sglang-kunlun/blob/docs/p800-bugfixes/docs/p800-fixes/B21/issue.en.md) · [`681d4ce`](https://github.com/QIW9/sglang-kunlun/commit/681d4cebe70db7bae2e98a7d9d77b40e62c65e47) · [`fix/kunlun-moe-route-weights...fix/kunlun-draft-cache-locations`](https://github.com/QIW9/sglang-kunlun/compare/fix/kunlun-moe-route-weights...fix/kunlun-draft-cache-locations)

The diff starts at [`fix/kunlun-moe-route-weights`](https://github.com/QIW9/sglang-kunlun/tree/9649bfa73f7d7461b1a8e1d9c5f8c60c3f92eb63). When submitting individually, land its prerequisites first.

<!-- FIX #xxxx -->
<!-- Replace the placeholder with the assigned issue number and remove the comment delimiters when submitting. -->

### Problem and impact

EAGLE supplies an INT64 `out_cache_loc`. The Kunlun operator writes in place to INT32. The wrapper discarded the converted temporary and returned normally, leaving stale slot IDs in the caller’s tensor.

The CPU mock isolates writeback. The device tests enter through SGLang’s `assign_draft_cache_locs_contiguous`.

### Implementation

Write directly into a contiguous INT32 destination. For other layouts or types, retain a contiguous INT32 temporary and copy its values back. Return early for empty outputs.

- [`sglang_kunlun/kernels/kernel_ops.py`](https://github.com/QIW9/sglang-kunlun/blob/681d4cebe70db7bae2e98a7d9d77b40e62c65e47/sglang_kunlun/kernels/kernel_ops.py)
- [`test/test_kunlun_draft_cache_locs.py`](https://github.com/QIW9/sglang-kunlun/blob/681d4cebe70db7bae2e98a7d9d77b40e62c65e47/test/test_kunlun_draft_cache_locs.py)

### Test environment and commands

TencentOS Server 3.2, two P800 OAM devices, driver 5.0.21.43. Python 3.10.22, SGLang 0.5.14, PyTorch 2.9.0+cu128 via torch_xmlir, kunlun_ops 0.1.204, xspeedgate_ops 1.4.0 and XCCL 3.1.8.1.

These commands assume a clean checkout with this fork as `origin` and a configured Kunlun runtime and plugin.

```bash
git fetch origin fix/kunlun-moe-route-weights fix/kunlun-draft-cache-locations
git switch --detach origin/fix/kunlun-draft-cache-locations
pre-commit run --from-ref origin/fix/kunlun-moe-route-weights --to-ref HEAD
pytest -q test/test_kunlun_draft_cache_locs.py
pytest -q test
```

### Validation results

On the P800 host, `pytest -q test` passed all 20 tests on this branch. In a separate PyTorch 2.9.0 CPU environment, 2 passed and 18 skipped for device or optional dependency requirements.

Four of seven cases failed on the baseline. The mock returned four -1 values. All seven now pass, including six device comparisons for (top-k, steps) of (1, 3), (2, 4) and (1, 1).

### Compatibility and limits

Coverage is limited to the contiguous draft writer. Full EAGLE serving and multi-page draft allocation were outside this check.

---

## Checklist (Required)

- [x] All code changes pass the [`pre-commit`](https://github.com/baidu-baige/sglang-kunlun/blob/main/CONTRIBUTING.md) checks.
- [x] Commits are signed off using `git commit -s`.
- [x] The PR title is properly classified (see below).

---

## PR Type

- `[Bugfix]` – Bug fixes
- `[Kernel]` – Kernel shims and operator implementations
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
