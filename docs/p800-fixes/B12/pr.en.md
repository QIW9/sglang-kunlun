<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# [Bugfix][Kernel][Attention] Allow in-page extensions with an empty free list

## PR Description

[Related issue description and reproduction](https://github.com/QIW9/sglang-kunlun/blob/docs/p800-bugfixes/docs/p800-fixes/B12/issue.en.md) · [`a62ed6f`](https://github.com/QIW9/sglang-kunlun/commit/a62ed6f9e20b87ea02fd879008b695bb730674e1) · [`fix/kunlun-extend-page-capacity...fix/kunlun-in-page-extend`](https://github.com/QIW9/sglang-kunlun/compare/fix/kunlun-extend-page-capacity...fix/kunlun-in-page-extend)

The diff starts at [`fix/kunlun-extend-page-capacity`](https://github.com/QIW9/sglang-kunlun/tree/8aeba8bd9746d362a16e80180f867b8e7730f36d). When submitting individually, land its prerequisites first.

<!-- FIX #xxxx -->
<!-- Replace the placeholder with the assigned issue number and remove the comment delimiters when submitting. -->

### Problem and impact

Two sequences grow from 124 and 127 tokens to 126 and 128. Both fit in their current pages. With an empty free list, both the Kunlun hook on the parent and the Kunlun subclass report `0 Tensor length` followed by status 1 from `alloc_extend_forward`. A control with one free page works.

The current pages still have space and only in-page offsets are needed. Use the same input with one free page as the control.

### Implementation

Check actual demand against capacity in both the parent hook and the subclass. Only after the check succeeds with an empty list, supply a temporary one-element zero tensor of the same dtype and device. The placeholder never enters the free list or counts toward capacity. Return early for empty extends in the parent hook too.

- [`sglang_kunlun/hooks/mem_cache/common.py`](https://github.com/QIW9/sglang-kunlun/blob/a62ed6f9e20b87ea02fd879008b695bb730674e1/sglang_kunlun/hooks/mem_cache/common.py)
- [`sglang_kunlun/hooks/mem_cache/kunlun_allocator.py`](https://github.com/QIW9/sglang-kunlun/blob/a62ed6f9e20b87ea02fd879008b695bb730674e1/sglang_kunlun/hooks/mem_cache/kunlun_allocator.py)
- [`test/test_kunlun_extend_allocator.py`](https://github.com/QIW9/sglang-kunlun/blob/a62ed6f9e20b87ea02fd879008b695bb730674e1/test/test_kunlun_extend_allocator.py)

### Test environment and commands

TencentOS Server 3.2, two P800 OAM devices, driver 5.0.21.43. Python 3.10.22, SGLang 0.5.14, PyTorch 2.9.0+cu128 via torch_xmlir, kunlun_ops 0.1.204, xspeedgate_ops 1.4.0 and XCCL 3.1.8.1.

These commands assume a clean checkout with this fork as `origin` and a configured Kunlun runtime and plugin.

```bash
git fetch origin fix/kunlun-extend-page-capacity fix/kunlun-in-page-extend
git switch --detach origin/fix/kunlun-in-page-extend
pre-commit run --from-ref origin/fix/kunlun-extend-page-capacity --to-ref HEAD
pytest -q test/test_kunlun_extend_allocator.py
pytest -q test
```

### Validation results

On the P800 host, `pytest -q test` passed all 15 tests on this branch. In a separate PyTorch 2.9.0 CPU environment, 7 passed and 8 skipped for device or optional dependency requirements.

- All three new cases previously failed. The CPU test checks a separate temporary input. P800 tests cover the hooked parent and subclass, checking output slots, capacity and a subsequent empty extend.
- All 1,752 device comparisons passed across two kernels, page sizes from 16 to 256, batches from 1 to 32, supplied and omitted counts, exact capacity, true shortages and zero free pages. This includes the 1,584 cases in B10.

### Compatibility and limits

Based on `fix/kunlun-extend-page-capacity`. The temporary input is limited to in-page extensions that have already passed the capacity check. The reproduction is at the allocator API and is not counted as a separate serving crash.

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
