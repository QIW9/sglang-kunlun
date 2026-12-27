<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# [Kernel] Inspect the replacement signature once per KernelLauncher

## PR Description

[Related issue description and reproduction](https://github.com/QIW9/sglang-kunlun/blob/docs/p800-bugfixes/docs/p800-fixes/O10/issue.en.md) · [`9f318ac`](https://github.com/QIW9/sglang-kunlun/commit/9f318acb21a3cdd7ca9dc496a1c6735593abde0d) · [`fix/kunlun-moe-route-weights...perf/kunlun-kernel-launcher`](https://github.com/QIW9/sglang-kunlun/compare/fix/kunlun-moe-route-weights...perf/kunlun-kernel-launcher)

The diff starts at [`fix/kunlun-moe-route-weights`](https://github.com/QIW9/sglang-kunlun/tree/9649bfa73f7d7461b1a8e1d9c5f8c60c3f92eb63). When submitting individually, land its prerequisites first.

<!-- FIX #xxxx -->
<!-- Replace the placeholder with the assigned issue number and remove the comment delimiters when submitting. -->

### Problem and impact

Each `kernel[grid]` invocation uses inspect.signature to decide whether to forward grid. The signature is stable, so repeated reflection adds overhead to short calls.

Check that two previously selected grids remain independent.

### Implementation

Return the implementation directly for ordinary calls. If a grid is required, bind the current grid in a closure and use setdefault to retain explicit overrides. Pass callable grids through untouched.

- [`sglang_kunlun/kernels/kernel_ops.py`](https://github.com/QIW9/sglang-kunlun/blob/9f318acb21a3cdd7ca9dc496a1c6735593abde0d/sglang_kunlun/kernels/kernel_ops.py)
- [`test/test_kunlun_kernel_launcher.py`](https://github.com/QIW9/sglang-kunlun/blob/9f318acb21a3cdd7ca9dc496a1c6735593abde0d/test/test_kunlun_kernel_launcher.py)

### Test environment and commands

TencentOS Server 3.2, two P800 OAM devices, driver 5.0.21.43. Python 3.10.22, SGLang 0.5.14, PyTorch 2.9.0+cu128 via torch_xmlir, kunlun_ops 0.1.204, xspeedgate_ops 1.4.0 and XCCL 3.1.8.1.

These commands assume a clean checkout with this fork as `origin` and a configured Kunlun runtime and plugin.

```bash
git fetch origin fix/kunlun-moe-route-weights perf/kunlun-kernel-launcher
git switch --detach origin/perf/kunlun-kernel-launcher
pre-commit run --from-ref origin/fix/kunlun-moe-route-weights --to-ref HEAD
pytest -q test/test_kunlun_kernel_launcher.py
pytest -q test
```

### Validation results

On the P800 host, `pytest -q test` passed all 17 tests on this branch. In a separate PyTorch 2.9.0 CPU environment, 5 passed and 12 skipped for device or optional dependency requirements.

Two of four regression cases observed repeated signature inspection originally. All four now pass. Ordinary mock dispatch fell from 10.122 µs to 0.170 µs and grid-aware dispatch from 11.047 µs to 0.447 µs.

### Compatibility and limits

The microbenchmark covers Python dispatch only. Rebuild the launcher when replacing its implementation. Device execution and serving throughput were outside this timing.

---

## Checklist (Required)

- [x] All code changes pass the [`pre-commit`](https://github.com/baidu-baige/sglang-kunlun/blob/main/CONTRIBUTING.md) checks.
- [x] Commits are signed off using `git commit -s`.
- [x] The PR title is properly classified (see below).

---

## PR Type

- `[Kernel]` – Kernel shims and operator implementations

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
