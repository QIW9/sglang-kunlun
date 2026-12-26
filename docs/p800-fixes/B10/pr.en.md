<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# [Bugfix][Kernel][Attention] Check extend capacity before dispatch and accept a page-count hint

## PR Description

[Related issue description and reproduction](https://github.com/QIW9/sglang-kunlun/blob/docs/p800-bugfixes/docs/p800-fixes/B10/issue.en.md) · [`8aeba8b`](https://github.com/QIW9/sglang-kunlun/commit/8aeba8bd9746d362a16e80180f867b8e7730f36d) · [`main...fix/kunlun-extend-page-capacity`](https://github.com/QIW9/sglang-kunlun/compare/main...fix/kunlun-extend-page-capacity)

<!-- FIX #xxxx -->
<!-- Replace the placeholder with the assigned issue number and remove the comment delimiters when submitting. -->

### Problem and impact

With a page size of 128, a zero prefix and a target length of 129, the batch needs two pages. The Kunlun subclass still dispatches with only one available. Even with sufficient capacity, the parent API’s `num_new_pages=2` causes a `TypeError: unexpected keyword argument`.

A test double records early dispatch on a shortage. The real operator did not receive an undersized page list.

### Implementation

Accept an optional count. Return an empty int64 tensor for an empty extend. Otherwise use the hint or compute demand from host lengths. Merge released pages in sorted pools when needed, check capacity, then dispatch and consume exactly the requested pages. In debug mode compare against the high 32 bits of the operator’s count.

- [`sglang_kunlun/hooks/mem_cache/kunlun_allocator.py`](https://github.com/QIW9/sglang-kunlun/blob/8aeba8bd9746d362a16e80180f867b8e7730f36d/sglang_kunlun/hooks/mem_cache/kunlun_allocator.py)
- [`test/test_kunlun_extend_allocator.py`](https://github.com/QIW9/sglang-kunlun/blob/8aeba8bd9746d362a16e80180f867b8e7730f36d/test/test_kunlun_extend_allocator.py)

### Test environment and commands

TencentOS Server 3.2, two P800 OAM devices, driver 5.0.21.43. Python 3.10.22, SGLang 0.5.14, PyTorch 2.9.0+cu128 via torch_xmlir, kunlun_ops 0.1.204, xspeedgate_ops 1.4.0 and XCCL 3.1.8.1.

These commands assume a clean checkout with this fork as `origin` and a configured Kunlun runtime and plugin.

```bash
git fetch origin main fix/kunlun-extend-page-capacity
git switch --detach origin/fix/kunlun-extend-page-capacity
pre-commit run --from-ref origin/main --to-ref HEAD
pytest -q test/test_kunlun_extend_allocator.py
pytest -q test
```

### Validation results

On the P800 host, `pytest -q test` passed all 12 tests on this branch. In a separate PyTorch 2.9.0 CPU environment, 6 passed and 6 skipped for device or optional dependency requirements.

- Five previously failing CPU cases now pass. They cover supplied and computed counts, no dispatch on shortages, released pages and empty extends.
- The exact-capacity P800 case passes with `USE_FAST_ALLOC_EXTEND_KUNLUN=0` and `1`. Another 1,584 comparisons cover slot values and remaining capacity across five page sizes, multiple batch sizes and actual shortages.

### Compatibility and limits

This branch targets the Kunlun subclass. A supplied count must correspond to the same batch lengths. B12 separately covers requests fitting in existing pages with no free pages. Its larger sweep includes these 1,584 comparisons.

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
