<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# [Bugfix][Kernel] Implement Gemma RMSNorm and its in-place residual variant on Kunlun

## PR Description

[Related issue description and reproduction](https://github.com/QIW9/sglang-kunlun/blob/docs/p800-bugfixes/docs/p800-fixes/B26/issue.en.md) · [`130355d`](https://github.com/QIW9/sglang-kunlun/commit/130355d134d3c6e70d11b1388fa257a876ca4ed2) · [`fix/kunlun-sgl-kernel-activation-exports...fix/kunlun-gemma-rmsnorm`](https://github.com/QIW9/sglang-kunlun/compare/fix/kunlun-sgl-kernel-activation-exports...fix/kunlun-gemma-rmsnorm)

The diff starts at [`fix/kunlun-sgl-kernel-activation-exports`](https://github.com/QIW9/sglang-kunlun/tree/48e36458a976ad3895748a6d138fce9fc1cb52ce). When submitting individually, land its prerequisites first.

<!-- FIX #xxxx -->
<!-- Replace the placeholder with the assigned issue number and remove the comment delimiters when submitting. -->

### Problem and impact

Warm-up of a reduced Qwen3-Next configuration on P800 fails at its first Gemma normalization call. The plugin binds ordinary RMSNorm only. Both `gemma_rmsnorm` and `gemma_fused_add_rmsnorm` reach placeholders in `sgl_kernel` and `sgl_kernel.elementwise`.

Gemma stores the scale as an offset from one. Applying ordinary RMSNorm scaling would change the output. Later layers also consume the saved residual sum.

### Implementation

Register the same adapters in both modules. Pass the original weight to `kunlun_ops.gemma_rmsnorm`, which adds one internally. FP16 uses `gemma_add_rmsnorm` to populate both buffers. BF16 performs `residual.add_(x)` first, then normalizes the result into x. Empty inputs return early.

- [`sglang_kunlun/bootstrap/sgl_kernel_stub.py`](https://github.com/QIW9/sglang-kunlun/blob/130355d134d3c6e70d11b1388fa257a876ca4ed2/sglang_kunlun/bootstrap/sgl_kernel_stub.py)
- [`sglang_kunlun/kernels/sgl_kernel_kunlun/layernorm.py`](https://github.com/QIW9/sglang-kunlun/blob/130355d134d3c6e70d11b1388fa257a876ca4ed2/sglang_kunlun/kernels/sgl_kernel_kunlun/layernorm.py)
- [`test/test_kunlun_gemma_norm.py`](https://github.com/QIW9/sglang-kunlun/blob/130355d134d3c6e70d11b1388fa257a876ca4ed2/test/test_kunlun_gemma_norm.py)

### Test environment and commands

TencentOS Server 3.2, two P800 OAM devices, driver 5.0.21.43. Python 3.10.22, SGLang 0.5.14, PyTorch 2.9.0+cu128 via torch_xmlir, kunlun_ops 0.1.204, xspeedgate_ops 1.4.0 and XCCL 3.1.8.1.

These commands assume a clean checkout with this fork as `origin` and a configured Kunlun runtime and plugin.

```bash
git fetch origin fix/kunlun-sgl-kernel-activation-exports fix/kunlun-gemma-rmsnorm
git switch --detach origin/fix/kunlun-gemma-rmsnorm
pre-commit run --from-ref origin/fix/kunlun-sgl-kernel-activation-exports --to-ref HEAD
pytest -q test/test_kunlun_gemma_norm.py
pytest -q test
```

### Validation results

On the P800 host, `pytest -q test` passed all 75 tests on this branch. In a separate PyTorch 2.9.0 CPU environment, 6 passed and 69 skipped for device or optional dependency requirements.

All eight targeted cases failed before the change and now pass. Residuals must match exactly. The output uses an FP32 reference with relative and absolute tolerances of 0.002 for FP16 and 0.01 for BF16. The fused BF16 path differed from PyTorch addition in 863 of 8192 residual elements, with a maximum absolute difference of 0.03125. Separate addition eliminated that discrepancy.

### Compatibility and limits

Validation covers normalization and residual writes through both entry points. The reduced Qwen3-Next configuration passed this call and then stopped at `fused_qkvzba_split_reshape_cat` in GDN because Triton had no compatible backend. Full model inference remains unverified.

---

## Checklist (Required)

- [x] All code changes pass the [`pre-commit`](https://github.com/baidu-baige/sglang-kunlun/blob/main/CONTRIBUTING.md) checks.
- [x] Commits are signed off using `git commit -s`.
- [x] The PR title is properly classified (see below).

---

## PR Type

- `[Bugfix]` – Bug fixes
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
