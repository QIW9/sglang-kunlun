<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# [Bugfix][Kernel][MoE] Fix grouped sigmoid gate arguments and empty inputs

## PR Description

[Related issue description and reproduction](https://github.com/QIW9/sglang-kunlun/blob/docs/p800-bugfixes/docs/p800-fixes/B14/issue.en.md) · [`2f4322f`](https://github.com/QIW9/sglang-kunlun/commit/2f4322f8f22d2c36f44462f96db873085a6eb852) · [`main...fix/kunlun-moe-gate-dispatch`](https://github.com/QIW9/sglang-kunlun/compare/main...fix/kunlun-moe-gate-dispatch)

<!-- FIX #xxxx -->
<!-- Replace the placeholder with the assigned issue number and remove the comment delimiters when submitting. -->

### Problem and impact

`sgl_kernel.moe_fused_gate` passes the statistics tensor as `block_static`. The installed operator expects `block_statistic` and raises `TypeError` before filling expert IDs and gate weights. A zero-row input also attempts a launch.

The correction bias affects ranking. Match weights by expert ID so a different order of the same expert set does not register as a numerical failure.

### Implementation

Pass the statistics buffer using the operator’s declared keyword, preserving its INT32 `[12, experts]` layout. Allocate the correctly shaped outputs before checking for an empty batch. The numerical reference ranks groups by the sum of their two best corrected scores and takes final weights from unbiased sigmoid probabilities.

- [`sglang_kunlun/kernels/sgl_kernel_kunlun/top_k.py`](https://github.com/QIW9/sglang-kunlun/blob/2f4322f8f22d2c36f44462f96db873085a6eb852/sglang_kunlun/kernels/sgl_kernel_kunlun/top_k.py)
- [`test/test_kunlun_moe_gate.py`](https://github.com/QIW9/sglang-kunlun/blob/2f4322f8f22d2c36f44462f96db873085a6eb852/test/test_kunlun_moe_gate.py)

### Test environment and commands

TencentOS Server 3.2, two P800 OAM devices, driver 5.0.21.43. Python 3.10.22, SGLang 0.5.14, PyTorch 2.9.0+cu128 via torch_xmlir, kunlun_ops 0.1.204, xspeedgate_ops 1.4.0 and XCCL 3.1.8.1.

These commands assume a clean checkout with this fork as `origin` and a configured Kunlun runtime and plugin.

```bash
git fetch origin main fix/kunlun-moe-gate-dispatch
git switch --detach origin/fix/kunlun-moe-gate-dispatch
pre-commit run --from-ref origin/main --to-ref HEAD
pytest -q test/test_kunlun_moe_gate.py
pytest -q test
```

### Validation results

On the P800 host, `pytest -q test` passed all 10 tests on this branch. In a separate PyTorch 2.9.0 CPU environment, 4 passed and 6 skipped for device or optional dependency requirements.

- All five new cases failed before the change and pass now. Three cover the call contract and empty inputs. Two use the real P800 kernel with scaling on and off.
- Match weights to expert IDs before comparing with PyTorch at `rtol=1e-4` and `atol=1e-6`.

### Compatibility and limits

This change covers direct calls to `moe_fused_gate`. Its restriction on fused shared experts remains. B18 covers the higher-level grouped dispatcher and shared slots.

---

## Checklist (Required)

- [x] All code changes pass the [`pre-commit`](https://github.com/baidu-baige/sglang-kunlun/blob/main/CONTRIBUTING.md) checks.
- [x] Commits are signed off using `git commit -s`.
- [x] The PR title is properly classified (see below).

---

## PR Type

- `[Bugfix]` – Bug fixes
- `[Kernel]` – Kernel shims and operator implementations
- `[MoE]` – Mixture-of-experts routing and token dispatch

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
