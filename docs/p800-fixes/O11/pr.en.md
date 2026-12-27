<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# [Kernel][Attention] Reduce synchronization when building chunked prefix KV indices

## PR Description

[Related issue description and reproduction](https://github.com/QIW9/sglang-kunlun/blob/docs/p800-bugfixes/docs/p800-fixes/O11/issue.en.md) · [`9f6db6c`](https://github.com/QIW9/sglang-kunlun/commit/9f6db6c15e10c763665fd75d395f9792aa650079) · [`fix/kunlun-moe-route-weights...perf/kunlun-prefix-indices`](https://github.com/QIW9/sglang-kunlun/compare/fix/kunlun-moe-route-weights...perf/kunlun-prefix-indices)

The diff starts at [`fix/kunlun-moe-route-weights`](https://github.com/QIW9/sglang-kunlun/tree/9649bfa73f7d7461b1a8e1d9c5f8c60c3f92eb63). When submitting individually, land its prerequisites first.

<!-- FIX #xxxx -->
<!-- Replace the placeholder with the assigned issue number and remove the comment delimiters when submitting. -->

### Problem and impact

The Python loop reads a request ID, start, length and output offset for each row. Even short prefixes incur repeated scalar synchronization as the batch grows.

Both single-row sizes regressed slightly. The measured gains apply to multi-row batches.

### Implementation

Return early for empty output and gather single rows on device. For two to eight rows outside capture, transfer packed metadata once and copy slices. Larger batches and capture use row IDs derived from lengths and a vector of column offsets.

- [`sglang_kunlun/kernels/kernel_ops.py`](https://github.com/QIW9/sglang-kunlun/blob/9f6db6c15e10c763665fd75d395f9792aa650079/sglang_kunlun/kernels/kernel_ops.py)
- [`test/test_kunlun_prefix_indices.py`](https://github.com/QIW9/sglang-kunlun/blob/9f6db6c15e10c763665fd75d395f9792aa650079/test/test_kunlun_prefix_indices.py)

### Test environment and commands

TencentOS Server 3.2, two P800 OAM devices, driver 5.0.21.43. Python 3.10.22, SGLang 0.5.14, PyTorch 2.9.0+cu128 via torch_xmlir, kunlun_ops 0.1.204, xspeedgate_ops 1.4.0 and XCCL 3.1.8.1.

These commands assume a clean checkout with this fork as `origin` and a configured Kunlun runtime and plugin.

```bash
git fetch origin fix/kunlun-moe-route-weights perf/kunlun-prefix-indices
git switch --detach origin/perf/kunlun-prefix-indices
pre-commit run --from-ref origin/fix/kunlun-moe-route-weights --to-ref HEAD
pytest -q test/test_kunlun_prefix_indices.py
pytest -q test
```

### Validation results

On the P800 host, `pytest -q test` passed all 38 tests on this branch. In a separate PyTorch 2.9.0 CPU environment, 13 passed and 25 skipped for device or optional dependency requirements.

All 25 new tests pass, including the upstream prefix mixin. At width 256 and 128 rows, time fell from 6945.56 µs to 148.14 µs. One row rose from 58.92 µs to 63.18 µs. The full comparison follows.

| Batch | Width | Before (µs) | After (µs) |
| --- | --- | --- | --- |
| 1 | 8 | 59.20 | 62.23 |
| 1 | 256 | 58.92 | 63.18 |
| 2 | 8 | 118.35 | 94.66 |
| 2 | 256 | 118.60 | 95.46 |
| 4 | 8 | 221.23 | 104.31 |
| 4 | 256 | 213.18 | 104.80 |
| 8 | 8 | 421.91 | 131.01 |
| 8 | 256 | 417.85 | 131.84 |
| 32 | 8 | 1727.77 | 147.25 |
| 32 | 256 | 1746.07 | 146.75 |
| 128 | 8 | 6856.04 | 148.08 |
| 128 | 256 | 6945.56 | 148.14 |

### Compatibility and limits

The upstream caller allocates exactly the number of valid tokens. Small multi-row eager calls still synchronize once. Serving throughput and all graph replay modes were outside the measurement.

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
