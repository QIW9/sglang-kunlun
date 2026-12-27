<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# [Bugfix][Kernel][MoE] Preserve skipped rows in expert-filtered SwiGLU

## PR Description

[Related issue description and reproduction](https://github.com/QIW9/sglang-kunlun/blob/docs/p800-bugfixes/docs/p800-fixes/B22/issue.en.md) · [`f483784`](https://github.com/QIW9/sglang-kunlun/commit/f483784ab175e40e397673edc07106c2641f8410) · [`fix/kunlun-moe-route-weights...fix/kunlun-moe-filtered-swiglu`](https://github.com/QIW9/sglang-kunlun/compare/fix/kunlun-moe-route-weights...fix/kunlun-moe-filtered-swiglu)

The diff starts at [`fix/kunlun-moe-route-weights`](https://github.com/QIW9/sglang-kunlun/tree/9649bfa73f7d7461b1a8e1d9c5f8c60c3f92eb63). When submitting individually, land its prerequisites first.

<!-- FIX #xxxx -->
<!-- Replace the placeholder with the assigned issue number and remove the comment delimiters when submitting. -->

### Problem and impact

The `silu_and_mul` implementation rejects expert filtering. Calls with per-token or per-block IDs stop at an assertion before computing the activation.

Expert -1 marks skipped rows. Tests check output identity as well as element values.

### Implementation

Compute filtered products in FP32. Divide the row index by the block size to select its expert and write with fixed-shape `torch.where`. Validate the step and ID coverage. Initialize skipped rows to zero when allocating the output.

- [`sglang_kunlun/kernels/kernel_ops.py`](https://github.com/QIW9/sglang-kunlun/blob/f483784ab175e40e397673edc07106c2641f8410/sglang_kunlun/kernels/kernel_ops.py)
- [`test/test_kunlun_filtered_swiglu.py`](https://github.com/QIW9/sglang-kunlun/blob/f483784ab175e40e397673edc07106c2641f8410/test/test_kunlun_filtered_swiglu.py)

### Test environment and commands

TencentOS Server 3.2, two P800 OAM devices, driver 5.0.21.43. Python 3.10.22, SGLang 0.5.14, PyTorch 2.9.0+cu128 via torch_xmlir, kunlun_ops 0.1.204, xspeedgate_ops 1.4.0 and XCCL 3.1.8.1.

These commands assume a clean checkout with this fork as `origin` and a configured Kunlun runtime and plugin.

```bash
git fetch origin fix/kunlun-moe-route-weights fix/kunlun-moe-filtered-swiglu
git switch --detach origin/fix/kunlun-moe-filtered-swiglu
pre-commit run --from-ref origin/fix/kunlun-moe-route-weights --to-ref HEAD
pytest -q test/test_kunlun_filtered_swiglu.py
pytest -q test
```

### Validation results

On the P800 host, `pytest -q test` passed all 30 tests on this branch. In a separate PyTorch 2.9.0 CPU environment, 6 passed and 24 skipped for device or optional dependency requirements.

All 17 new tests failed originally and now pass. Twelve device tests cover FP16 and BF16, 2D and 3D inputs and three block sizes. The rest check preserved rows, allocation and invalid arguments.

### Compatibility and limits

Only the JIT activation replacement changes. Routing weights and expert communication are unchanged. The filtered path requires FP32 intermediates.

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
