<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# [Bugfix][Kernel][MoE] Implement in-place softmax and sigmoid top-k for non-grouped MoE

## PR Description

[Related issue description and reproduction](https://github.com/QIW9/sglang-kunlun/blob/docs/p800-bugfixes/docs/p800-fixes/B17/issue.en.md) · [`762f783`](https://github.com/QIW9/sglang-kunlun/commit/762f7835dae2d895403915a7eeafd97235238c49) · [`fix/kunlun-moe-gate-dispatch...fix/kunlun-moe-topk-stubs`](https://github.com/QIW9/sglang-kunlun/compare/fix/kunlun-moe-gate-dispatch...fix/kunlun-moe-topk-stubs)

The diff starts at [`fix/kunlun-moe-gate-dispatch`](https://github.com/QIW9/sglang-kunlun/tree/2f4322f8f22d2c36f44462f96db873085a6eb852). When submitting individually, land its prerequisites first.

<!-- FIX #xxxx -->
<!-- Replace the placeholder with the assigned issue number and remove the comment delimiters when submitting. -->

### Problem and impact

Through `select_experts` the plugin still exposes `sgl_kernel.topk_softmax` and `topk_sigmoid` as stubs that raise `NotImplementedError`. A two-device, randomly initialized tiny Qwen3MoE service exits during the softmax step of warmup.

Both entry points must fill caller-owned weight and index tensors in place. Returning new tensors alone would leave the caller reading uninitialized buffers.

### Implementation

Bind both in-place APIs. Use Kunlun softmax top-k kernels with or without normalization for compatible unbiased inputs, checking shape, type and contiguity. The PyTorch FP32 paths handle other cases, soft capping, bias and empty batches. Protect normalization against all-zero probabilities.

- [`sglang_kunlun/bootstrap/sgl_kernel_stub.py`](https://github.com/QIW9/sglang-kunlun/blob/762f7835dae2d895403915a7eeafd97235238c49/sglang_kunlun/bootstrap/sgl_kernel_stub.py)
- [`sglang_kunlun/kernels/sgl_kernel_kunlun/top_k.py`](https://github.com/QIW9/sglang-kunlun/blob/762f7835dae2d895403915a7eeafd97235238c49/sglang_kunlun/kernels/sgl_kernel_kunlun/top_k.py)
- [`test/test_kunlun_moe_topk.py`](https://github.com/QIW9/sglang-kunlun/blob/762f7835dae2d895403915a7eeafd97235238c49/test/test_kunlun_moe_topk.py)

### Test environment and commands

TencentOS Server 3.2, two P800 OAM devices, driver 5.0.21.43. Python 3.10.22, SGLang 0.5.14, PyTorch 2.9.0+cu128 via torch_xmlir, kunlun_ops 0.1.204, xspeedgate_ops 1.4.0 and XCCL 3.1.8.1.

These commands assume a clean checkout with this fork as `origin` and a configured Kunlun runtime and plugin.

```bash
git fetch origin fix/kunlun-moe-gate-dispatch fix/kunlun-moe-topk-stubs
git switch --detach origin/fix/kunlun-moe-topk-stubs
pre-commit run --from-ref origin/fix/kunlun-moe-gate-dispatch --to-ref HEAD
pytest -q test/test_kunlun_moe_topk.py
pytest -q test
```

### Validation results

On the P800 host, `pytest -q test` passed all 33 tests on this branch. In a separate PyTorch 2.9.0 CPU environment, 9 passed and 24 skipped for device or optional dependency requirements.

- All 23 new cases failed before this change and now pass. Eighteen use the P800 routing path across FP16, BF16 and FP32. Five cover in-place output, bias, soft capping and edge cases.
- After integration, the tiny TP2 service starts with eager execution, decode graphs and chunked prefill. All three configurations agree on 24/24 outputs. Twelve inputs of lengths 3–513 run individually and in batches.
- Each TP2 configuration matches 18/24 FP32 CPU outputs. TP1 matches 20/24 and agrees with TP2 on 22/24. These differences preclude a claim of full model-level equivalence.

### Compatibility and limits

Large pretrained MoE models, expert parallelism and DeepEP were not verified. The numerical assertions cover routing in isolation. The serving check demonstrates warmup and generation on the tiny model.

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
