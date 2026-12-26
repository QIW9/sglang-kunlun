<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# [Bugfix][Kernel][Attention] Allocate decode pages for the rows crossing a boundary

## PR Description

[Related issue description and reproduction](https://github.com/QIW9/sglang-kunlun/blob/docs/p800-bugfixes/docs/p800-fixes/B6/issue.en.md) · [`363f42c`](https://github.com/QIW9/sglang-kunlun/commit/363f42cb4ced26c360ee8abc10a733d0d71cfbd2) · [`main...fix/kunlun-decode-page-tail`](https://github.com/QIW9/sglang-kunlun/compare/main...fix/kunlun-decode-page-tail)

<!-- FIX #xxxx -->
<!-- Replace the placeholder with the assigned issue number and remove the comment delimiters when submitting. -->

### Problem and impact

Six of nine decode rows need a new page. The allocator treats the kernel’s padded read width of 16 as the minimum free capacity. Both ranks report `Decode out of memory` and the connection closes with 1,920 tokens, or 15 pages of 128 tokens, still available.

Capacity and kernel read width are separate quantities. Nine rows round up to 16, but only six rows cross a page boundary.

### Implementation

Compute demand from the host lengths and merge released pages if necessary. Keep the kernel when the free list covers the padded read width. Otherwise, assign page starts to crossing rows in batch order and return int64 slots.

- [`sglang_kunlun/hooks/mem_cache/kunlun_allocator.py`](https://github.com/QIW9/sglang-kunlun/blob/363f42cb4ced26c360ee8abc10a733d0d71cfbd2/sglang_kunlun/hooks/mem_cache/kunlun_allocator.py)
- [`test/test_kunlun_decode_allocator.py`](https://github.com/QIW9/sglang-kunlun/blob/363f42cb4ced26c360ee8abc10a733d0d71cfbd2/test/test_kunlun_decode_allocator.py)

### Test environment and commands

TencentOS Server 3.2, two P800 OAM devices, driver 5.0.21.43. Python 3.10.22, SGLang 0.5.14, PyTorch 2.9.0+cu128 via torch_xmlir, kunlun_ops 0.1.204, xspeedgate_ops 1.4.0 and XCCL 3.1.8.1.

These commands assume a clean checkout with this fork as `origin` and a configured Kunlun runtime and plugin.

```bash
git fetch origin main fix/kunlun-decode-page-tail
git switch --detach origin/fix/kunlun-decode-page-tail
pre-commit run --from-ref origin/main --to-ref HEAD
pytest -q test/test_kunlun_decode_allocator.py
pytest -q test
```

### Validation results

On the P800 host, `pytest -q test` passed all 11 tests on this branch. In a separate PyTorch 2.9.0 CPU environment, 7 passed and 4 skipped for device or optional dependency requirements.

- All six cases in `pytest -q test/test_kunlun_decode_allocator.py` pass, including true exhaustion, zero demand, released pages and forced Torch execution.
- Checked 2,530 allocation and release combinations on P800 across page sizes 16, 32, 64, 128 and 256.
- Qwen3-0.6B TP2 matched the larger pool on full output IDs for 36/36 boundary and 222/222 pressure requests. Churn matched the CPU reference on 380/380 requests and the regular suite on 44/44.

### Compatibility and limits

Preserves kernel padding requirements and the return value on true exhaustion. The change is confined to decode allocation.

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
