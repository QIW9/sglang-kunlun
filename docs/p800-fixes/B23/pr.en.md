<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# [Bugfix][Kernel][MoE] Implement gated GELU and squared ReLU on Kunlun

## PR Description

[Related issue description and reproduction](https://github.com/QIW9/sglang-kunlun/blob/docs/p800-bugfixes/docs/p800-fixes/B23/issue.en.md) · [`10c6a5b`](https://github.com/QIW9/sglang-kunlun/commit/10c6a5be2c6f336c9b7d8e087da1620fa530b2f3) · [`fix/kunlun-moe-filtered-swiglu...fix/kunlun-gelu-relu-activations`](https://github.com/QIW9/sglang-kunlun/compare/fix/kunlun-moe-filtered-swiglu...fix/kunlun-gelu-relu-activations)

The diff starts at [`fix/kunlun-moe-filtered-swiglu`](https://github.com/QIW9/sglang-kunlun/tree/f483784ab175e40e397673edc07106c2641f8410). When submitting individually, land its prerequisites first.

<!-- FIX #xxxx -->
<!-- Replace the placeholder with the assigned issue number and remove the comment delimiters when submitting. -->

### Problem and impact

The plugin replaces SiLU, but three other functions in `sglang.jit_kernel.activation` still dispatch to the original JIT. On this host the first GELU call starts a CUDA build that fails before the activation can return.

On a follow-up build, nvcc rejected the host compiler. The error text depends on the toolchain. Check whether execution reaches CUDA compilation.

### Implementation

Register three JIT replacements. Evaluate gated products or the squared positive part in FP32 before converting to the input type. Reuse B22 for filtered writes.

- [`sglang_kunlun/kernels/kernel_ops.py`](https://github.com/QIW9/sglang-kunlun/blob/10c6a5be2c6f336c9b7d8e087da1620fa530b2f3/sglang_kunlun/kernels/kernel_ops.py)
- [`test/test_kunlun_gelu_relu.py`](https://github.com/QIW9/sglang-kunlun/blob/10c6a5be2c6f336c9b7d8e087da1620fa530b2f3/test/test_kunlun_gelu_relu.py)

### Test environment and commands

TencentOS Server 3.2, two P800 OAM devices, driver 5.0.21.43. Python 3.10.22, SGLang 0.5.14, PyTorch 2.9.0+cu128 via torch_xmlir, kunlun_ops 0.1.204, xspeedgate_ops 1.4.0 and XCCL 3.1.8.1.

These commands assume a clean checkout with this fork as `origin` and a configured Kunlun runtime and plugin.

```bash
git fetch origin fix/kunlun-moe-filtered-swiglu fix/kunlun-gelu-relu-activations
git switch --detach origin/fix/kunlun-gelu-relu-activations
pre-commit run --from-ref origin/fix/kunlun-moe-filtered-swiglu --to-ref HEAD
pytest -q test/test_kunlun_gelu_relu.py
pytest -q test
```

### Validation results

On the P800 host, `pytest -q test` passed all 61 tests on this branch. In a separate PyTorch 2.9.0 CPU environment, 6 passed and 55 skipped for device or optional dependency requirements.

The isolated baseline rerun stopped after 18 failures. All 27 activation cases and four expert-filter tests pass after the change. The P800 tests call the JIT API and SGLang layers.

### Compatibility and limits

This branch covers JIT entry points. B25 covers direct imports from sgl_kernel. No large GELU model was served.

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
