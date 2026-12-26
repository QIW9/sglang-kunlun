<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# [Bugfix][Kernel][MoE] Connect the single-group 384-expert Kimi K2 gate

## PR Description

[Related issue description and reproduction](https://github.com/QIW9/sglang-kunlun/blob/docs/p800-bugfixes/docs/p800-fixes/B19/issue.en.md) · [`c9fde22`](https://github.com/QIW9/sglang-kunlun/commit/c9fde2227c5d804ba3394060e0421a637d3164a6) · [`fix/kunlun-moe-topk-stubs...fix/kunlun-kimi-router`](https://github.com/QIW9/sglang-kunlun/compare/fix/kunlun-moe-topk-stubs...fix/kunlun-kimi-router)

The diff starts at [`fix/kunlun-moe-topk-stubs`](https://github.com/QIW9/sglang-kunlun/tree/762f7835dae2d895403915a7eeafd97235238c49). When submitting individually, land its prerequisites first.

<!-- FIX #xxxx -->
<!-- Replace the placeholder with the assigned issue number and remove the comment delimiters when submitting. -->

### Problem and impact

With 384 experts and one group, SGLang calls `sgl_kernel.kimi_k2_moe_fused_gate`. The plugin stub raises `NotImplementedError` even though a matching operator is available locally.

One group of 384 experts selects a dedicated implementation. Multi-group routing tests do not cover this entry point.

### Implementation

Bind the dedicated function during plugin initialization and pass contiguous inputs to `kunlun_ops.moe_fused_gate_kimi_k2`. Convert a missing scale to one and preserve normalization and output scaling semantics. Return empty FP32 weights and INT32 IDs for zero rows.

- [`sglang_kunlun/bootstrap/sgl_kernel_stub.py`](https://github.com/QIW9/sglang-kunlun/blob/c9fde2227c5d804ba3394060e0421a637d3164a6/sglang_kunlun/bootstrap/sgl_kernel_stub.py)
- [`sglang_kunlun/kernels/sgl_kernel_kunlun/top_k.py`](https://github.com/QIW9/sglang-kunlun/blob/c9fde2227c5d804ba3394060e0421a637d3164a6/sglang_kunlun/kernels/sgl_kernel_kunlun/top_k.py)
- [`test/test_kunlun_kimi_gate.py`](https://github.com/QIW9/sglang-kunlun/blob/c9fde2227c5d804ba3394060e0421a637d3164a6/test/test_kunlun_kimi_gate.py)

### Test environment and commands

TencentOS Server 3.2, two P800 OAM devices, driver 5.0.21.43. Python 3.10.22, SGLang 0.5.14, PyTorch 2.9.0+cu128 via torch_xmlir, kunlun_ops 0.1.204, xspeedgate_ops 1.4.0 and XCCL 3.1.8.1.

These commands assume a clean checkout with this fork as `origin` and a configured Kunlun runtime and plugin.

```bash
git fetch origin fix/kunlun-moe-topk-stubs fix/kunlun-kimi-router
git switch --detach origin/fix/kunlun-kimi-router
pre-commit run --from-ref origin/fix/kunlun-moe-topk-stubs --to-ref HEAD
pytest -q test/test_kunlun_kimi_gate.py
pytest -q test
```

### Validation results

On the P800 host, `pytest -q test` passed all 46 tests on this branch. In a separate PyTorch 2.9.0 CPU environment, 9 passed and 37 skipped for device or optional dependency requirements.

- All 13 new cases failed originally and pass now. Twelve nonempty cases cover top-k of four and eight, both normalization settings and three scale combinations. A separate case checks an empty input.
- Compare INT32 expert IDs and FP32 weights element by element at `rtol=1e-4` and `atol=1e-6`.

### Compatibility and limits

Coverage includes the high-level routing API and the single-group 384-expert operator. Full Kimi K2 weights and distributed expert communication were not tested.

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
