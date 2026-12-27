<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# [Bugfix][Kernel][Platform] Expose Kunlun activations through both sgl_kernel namespaces

## PR Description

[Related issue description and reproduction](https://github.com/QIW9/sglang-kunlun/blob/docs/p800-bugfixes/docs/p800-fixes/B25/issue.en.md) · [`48e3645`](https://github.com/QIW9/sglang-kunlun/commit/48e36458a976ad3895748a6d138fce9fc1cb52ce) · [`fix/kunlun-gelu-relu-activations...fix/kunlun-sgl-kernel-activation-exports`](https://github.com/QIW9/sglang-kunlun/compare/fix/kunlun-gelu-relu-activations...fix/kunlun-sgl-kernel-activation-exports)

The diff starts at [`fix/kunlun-gelu-relu-activations`](https://github.com/QIW9/sglang-kunlun/tree/10c6a5be2c6f336c9b7d8e087da1620fa530b2f3). When submitting individually, land its prerequisites first.

<!-- FIX #xxxx -->
<!-- Replace the placeholder with the assigned issue number and remove the comment delimiters when submitting. -->

### Problem and impact

B23 covers the JIT path. Three attributes on both `sgl_kernel` and `sgl_kernel.elementwise` still resolve to placeholders. Imports succeed but the first call raises NotImplementedError.

The XPU activation branch in SGLang 0.5.14 imports both gated GELU functions directly. Squared ReLU is checked separately as a direct compatibility call.

### Implementation

Bind lightweight wrappers in both namespaces. Defer importing the implementations until invocation so the MoE operator schemas are registered before layer imports. Keep existing SiLU and normalization bindings.

- [`sglang_kunlun/bootstrap/sgl_kernel_stub.py`](https://github.com/QIW9/sglang-kunlun/blob/48e36458a976ad3895748a6d138fce9fc1cb52ce/sglang_kunlun/bootstrap/sgl_kernel_stub.py)
- [`sglang_kunlun/kernels/sgl_kernel_kunlun/elementwise.py`](https://github.com/QIW9/sglang-kunlun/blob/48e36458a976ad3895748a6d138fce9fc1cb52ce/sglang_kunlun/kernels/sgl_kernel_kunlun/elementwise.py)
- [`test/test_kunlun_activation_exports.py`](https://github.com/QIW9/sglang-kunlun/blob/48e36458a976ad3895748a6d138fce9fc1cb52ce/test/test_kunlun_activation_exports.py)

### Test environment and commands

TencentOS Server 3.2, two P800 OAM devices, driver 5.0.21.43. Python 3.10.22, SGLang 0.5.14, PyTorch 2.9.0+cu128 via torch_xmlir, kunlun_ops 0.1.204, xspeedgate_ops 1.4.0 and XCCL 3.1.8.1.

These commands assume a clean checkout with this fork as `origin` and a configured Kunlun runtime and plugin.

```bash
git fetch origin fix/kunlun-gelu-relu-activations fix/kunlun-sgl-kernel-activation-exports
git switch --detach origin/fix/kunlun-sgl-kernel-activation-exports
pre-commit run --from-ref origin/fix/kunlun-gelu-relu-activations --to-ref HEAD
pytest -q test/test_kunlun_activation_exports.py
pytest -q test
```

### Validation results

On the P800 host, `pytest -q test` passed all 67 tests on this branch. In a separate PyTorch 2.9.0 CPU environment, 6 passed and 61 skipped for device or optional dependency requirements.

All six cases raised NotImplementedError on the baseline and now pass. In a fresh process the integration also started a two-device random Qwen3MoE service and matched the B24 control on 24/24 outputs.

### Compatibility and limits

These tests cover the Python compatibility APIs and plugin startup. Third-party binary extensions were outside the check. The MoE comparison uses the same devices on both revisions.

---

## Checklist (Required)

- [x] All code changes pass the [`pre-commit`](https://github.com/baidu-baige/sglang-kunlun/blob/main/CONTRIBUTING.md) checks.
- [x] Commits are signed off using `git commit -s`.
- [x] The PR title is properly classified (see below).

---

## PR Type

- `[Bugfix]` – Bug fixes
- `[Kernel]` – Kernel shims and operator implementations
- `[Platform]` – Platform activation and device integration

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
