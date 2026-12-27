<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# [Kernel][Attention] Expand per-request offsets once to build token positions

## PR Description

[Related issue description and reproduction](https://github.com/QIW9/sglang-kunlun/blob/docs/p800-bugfixes/docs/p800-fixes/O12/issue.en.md) · [`f1bd816`](https://github.com/QIW9/sglang-kunlun/commit/f1bd816f790efcd914094c13f81e9224a0b59e64) · [`fix/kunlun-moe-route-weights...perf/kunlun-sequence-expansion`](https://github.com/QIW9/sglang-kunlun/compare/fix/kunlun-moe-route-weights...perf/kunlun-sequence-expansion)

The diff starts at [`fix/kunlun-moe-route-weights`](https://github.com/QIW9/sglang-kunlun/tree/9649bfa73f7d7461b1a8e1d9c5f8c60c3f92eb63). When submitting individually, land its prerequisites first.

<!-- FIX #xxxx -->
<!-- Replace the placeholder with the assigned issue number and remove the comment delimiters when submitting. -->

### Problem and impact

The existing implementation calls repeat_interleave separately for request starts and cumulative offsets, then performs arithmetic on both full vectors. The caller already knows the final output length.

The regression includes one extra padded metadata row and checks that the adjacent destination column stays untouched.

### Implementation

Use only the first N requests, combine starts and offsets in the destination type and pass the known output size to repeat_interleave. Return early on empty output and write through the supplied view with copy_.

- [`sglang_kunlun/kernels/kernel_ops.py`](https://github.com/QIW9/sglang-kunlun/blob/f1bd816f790efcd914094c13f81e9224a0b59e64/sglang_kunlun/kernels/kernel_ops.py)
- [`test/test_kunlun_sequence_expansion.py`](https://github.com/QIW9/sglang-kunlun/blob/f1bd816f790efcd914094c13f81e9224a0b59e64/test/test_kunlun_sequence_expansion.py)

### Test environment and commands

TencentOS Server 3.2, two P800 OAM devices, driver 5.0.21.43. Python 3.10.22, SGLang 0.5.14, PyTorch 2.9.0+cu128 via torch_xmlir, kunlun_ops 0.1.204, xspeedgate_ops 1.4.0 and XCCL 3.1.8.1.

These commands assume a clean checkout with this fork as `origin` and a configured Kunlun runtime and plugin.

```bash
git fetch origin fix/kunlun-moe-route-weights perf/kunlun-sequence-expansion
git switch --detach origin/perf/kunlun-sequence-expansion
pre-commit run --from-ref origin/fix/kunlun-moe-route-weights --to-ref HEAD
pytest -q test/test_kunlun_sequence_expansion.py
pytest -q test
```

### Validation results

On the P800 host, `pytest -q test` passed all 30 tests on this branch. In a separate PyTorch 2.9.0 CPU environment, 9 passed and 21 skipped for device or optional dependency requirements.

All 17 new tests pass, including the upstream seqlens_expand_triton API, two integer types and strided output. At width 256 and 128 rows, time fell from 289.24 µs to 108.47 µs.

| Batch | Width | Before (µs) | After (µs) |
| --- | --- | --- | --- |
| 1 | 8 | 297.95 | 112.20 |
| 1 | 256 | 301.78 | 113.15 |
| 2 | 8 | 284.98 | 107.77 |
| 2 | 256 | 291.61 | 107.55 |
| 4 | 8 | 285.39 | 107.75 |
| 4 | 256 | 290.80 | 107.68 |
| 8 | 8 | 283.00 | 107.05 |
| 8 | 256 | 287.32 | 108.94 |
| 32 | 8 | 287.86 | 108.28 |
| 32 | 256 | 289.79 | 108.80 |
| 128 | 8 | 287.70 | 107.98 |
| 128 | 256 | 289.24 | 108.47 |

### Compatibility and limits

Timings cover position expansion. The known output size must equal the sum of valid extension lengths. These data do not measure end-to-end DSA model performance.

---

## Checklist (Required)

- [x] All code changes pass the [`pre-commit`](https://github.com/baidu-baige/sglang-kunlun/blob/main/CONTRIBUTING.md) checks.
- [x] Commits are signed off using `git commit -s`.
- [x] The PR title is properly classified (see below).

---

## PR Type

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
